#!/usr/bin/env python3
"""
Comprehensive evaluation script for AdaMem across all benchmark groups.

Benchmark groups:
    A (distributed fusion): longbench (multi-doc QA), hotpotqa, musique
    B (exact recall): needle-in-haystack (synthetic)
    C (global understanding): longbench (summarization subsets)
    D (sparse lookup): single-doc QA

Usage:
    python experiments/step3_evaluate.py \
        --checkpoint outputs/phase2/final/ \
        --benchmarks all \
        --output_dir results/

    python experiments/step3_evaluate.py \
        --checkpoint outputs/phase2/final/ \
        --benchmarks hotpotqa needle-in-haystack \
        --output_dir results/ \
        --max_samples 200
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.config import AdaMemConfig
from adamem.data.chunking import chunk_token_ids
from adamem.evaluation.metrics import EvalMetrics, compute_em, compute_f1, compute_rouge
from adamem.models.adamem import AdaMem
from adamem.utils.checkpoints import resolve_checkpoint_path
from adamem.utils.misc import get_device, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("step3_evaluate")


# ---------------------------------------------------------------------------
# Benchmark group definitions
# ---------------------------------------------------------------------------

BENCHMARK_GROUPS: dict[str, list[str]] = {
    "A": ["longbench_multidoc", "hotpotqa", "musique"],
    "B": ["needle-in-haystack"],
    "C": ["longbench_summarization"],
    "D": ["longbench_singledoc"],
}

BENCHMARK_CONFIGS: dict[str, dict[str, Any]] = {
    "longbench": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["qasper"],
        "format": "longbench",
        "metrics": ["f1", "em", "rouge1", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
    # Group A: Distributed fusion
    "longbench_multidoc": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["qasper", "multifieldqa_en", "2wikimqa"],
        "format": "longbench",
        "metrics": ["f1", "em", "rouge1", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
    "hotpotqa": {
        "dataset_name": "hotpot_qa",
        "subsets": ["distractor"],
        "format": "hotpot_qa",
        "metrics": ["f1", "em"],
        "max_gen_len": 128,
        "split": "validation",
    },
    "musique": {
        "dataset_name": "musique",
        "subsets": [None],
        "format": "qa_generic",
        "metrics": ["f1", "em"],
        "max_gen_len": 128,
        "split": "validation",
    },
    # Group B: Exact recall
    "needle-in-haystack": {
        "synthetic": True,
        "metrics": ["em"],
        "max_gen_len": 64,
    },
    # Group C: Global understanding (summarization)
    "longbench_summarization": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["gov_report", "multi_news"],
        "format": "longbench",
        "metrics": ["rouge1", "rouge2", "rougeL"],
        "max_gen_len": 512,
        "split": "test",
    },
    # Group D: Sparse lookup (single-doc QA)
    "longbench_singledoc": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["narrativeqa", "qasper"],
        "format": "longbench",
        "metrics": ["f1", "em", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
    "narrativeqa": {
        "dataset_name": "narrativeqa",
        "subsets": [None],
        "format": "narrativeqa",
        "metrics": ["f1", "rouge1", "rouge2", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
}


def get_all_benchmark_names() -> list[str]:
    """Return all available benchmark names."""
    return list(BENCHMARK_CONFIGS.keys())


def resolve_benchmark_names(names: list[str]) -> list[str]:
    """Resolve 'all' and group letters to individual benchmark names."""
    resolved = []
    for name in names:
        name_upper = name.upper()
        if name.lower() == "all":
            resolved.extend(get_all_benchmark_names())
        elif name_upper in BENCHMARK_GROUPS:
            resolved.extend(BENCHMARK_GROUPS[name_upper])
        elif name in BENCHMARK_CONFIGS:
            resolved.append(name)
        else:
            logger.warning("Unknown benchmark: '%s'. Skipping.", name)
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for n in resolved:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(
    checkpoint_dir: str | Path,
    device: torch.device,
    config_path: str | None = None,
) -> AdaMem:
    """
    Load an AdaMem model from a checkpoint directory.

    The directory should contain model.pt (component state dicts) and
    optionally config.yaml. If config.yaml is not in the checkpoint dir,
    a config_path must be provided.
    """
    checkpoint_dir = resolve_checkpoint_path(checkpoint_dir)
    if checkpoint_dir.is_file():
        logger.info("Loading legacy checkpoint file from %s", checkpoint_dir)
        ckpt = torch.load(checkpoint_dir, map_location="cpu", weights_only=False)
        model_config = ckpt.get("config")
        if model_config is None:
            model_config = ckpt.get("model_config")
        if model_config is None:
            raise ValueError(
                f"Legacy checkpoint file does not contain a model config: {checkpoint_dir}"
            )
        if not isinstance(model_config, AdaMemConfig) and not isinstance(model_config, dict):
            # Old scripts/evaluate stored ModelConfig directly.
            config_model = model_config
        else:
            config_model = (
                model_config.model
                if isinstance(model_config, AdaMemConfig)
                else AdaMemConfig.from_dict({"model": model_config}).model
            )
        model = AdaMem(config_model)
        model.setup_llm(freeze=True, dtype=torch.bfloat16 if device.type != "cpu" else torch.float32)
        state_dict = ckpt.get("model_state_dict")
        if state_dict is None:
            raise ValueError(f"Legacy checkpoint file missing model_state_dict: {checkpoint_dir}")
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()
        return model

    # Find config
    config_file = checkpoint_dir / "config.yaml"
    if not config_file.exists() and config_path is not None:
        config_file = Path(config_path)
    if not config_file.exists():
        # Walk up directories to find config
        for parent in checkpoint_dir.parents:
            candidate = parent / "config.yaml"
            if candidate.exists():
                config_file = candidate
                break

    if not config_file.exists():
        raise FileNotFoundError(
            f"No config.yaml found in {checkpoint_dir} or its parents. "
            "Provide --config explicitly."
        )

    logger.info("Loading config from %s", config_file)
    config = AdaMemConfig.from_yaml(config_file)

    # Build model
    model = AdaMem(config.model)
    dtype = torch.bfloat16 if config.training.bf16 else torch.float32
    model.setup_llm(freeze=True, dtype=dtype)

    # Load checkpoint weights
    model_path = checkpoint_dir / "model.pt"
    if model_path.exists():
        logger.info("Loading model weights from %s", model_path)
        state = torch.load(model_path, map_location=device, weights_only=True)
        if "chunk_encoder" in state:
            model.chunk_encoder.load_state_dict(state["chunk_encoder"])
        if "resampler" in state:
            model.resampler.load_state_dict(state["resampler"])
        if "projection" in state:
            model.projection.load_state_dict(state["projection"])
    else:
        logger.warning("No model.pt found in %s. Using untrained model.", checkpoint_dir)

    model = model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Dataset loading helpers
# ---------------------------------------------------------------------------

def load_benchmark_samples(
    benchmark_name: str,
    config: dict[str, Any],
    max_samples: int | None = None,
) -> list[dict[str, str]]:
    """
    Load samples for a standard (non-synthetic) benchmark.

    Returns list of dicts with keys: context, question, answer, (subset).
    """
    from adamem.data.task_data import get_format_parser

    parser = get_format_parser(config["format"])
    all_samples: list[dict[str, str]] = []

    for subset in config.get("subsets", [None]):
        raw_items = None

        # Try standard datasets.load_dataset first
        try:
            from datasets import load_dataset

            kwargs: dict[str, Any] = {
                "split": config["split"],
            }
            if subset is not None:
                kwargs["name"] = subset

            ds = load_dataset(config["dataset_name"], **kwargs)
            raw_items = list(ds)

        except Exception as e:
            logger.warning(
                "  load_dataset failed for %s/%s: %s",
                config["dataset_name"],
                subset,
                e,
            )

        # Fallback: load from zip archive (LongBench-style)
        if raw_items is None and subset is not None:
            try:
                from adamem.data.task_data import _load_longbench_from_zip
                logger.info("  Falling back to zip download for %s/%s", config["dataset_name"], subset)
                raw_items = _load_longbench_from_zip(config["dataset_name"], subset)
            except Exception as exc:
                logger.warning("  Zip fallback failed for %s/%s: %s", config["dataset_name"], subset, exc)

        if raw_items is None:
            continue

        n = 0
        for item in raw_items:
            parsed = parser(item)
            if not parsed["context"]:
                continue
            # Summarization tasks have empty question; provide a default prompt
            if not parsed["question"]:
                parsed["question"] = "Summarize the document."
            parsed["subset"] = subset or config["dataset_name"]
            all_samples.append(parsed)
            n += 1
            if max_samples is not None and len(all_samples) >= max_samples:
                break

        logger.info(
            "  Loaded %d samples from %s/%s",
            n,
            config["dataset_name"],
            subset or "default",
        )

        if max_samples is not None and len(all_samples) >= max_samples:
            break

    return all_samples


# ---------------------------------------------------------------------------
# Needle-in-Haystack synthetic test
# ---------------------------------------------------------------------------

NEEDLE_FACT = "The magic number is 42."
NEEDLE_QUESTION = "What is the magic number?"
NEEDLE_ANSWER = "42"

HAYSTACK_FILLER = (
    "The history of computing spans many decades and involves numerous "
    "innovations. Early mechanical calculators gave way to electronic "
    "vacuum tube computers in the mid-twentieth century. The invention "
    "of the transistor revolutionized electronics, leading to smaller "
    "and more powerful machines. Integrated circuits further miniaturized "
    "components, enabling the personal computer revolution of the 1980s. "
    "Networking technology connected these machines, eventually creating "
    "the global internet. Software development methodologies evolved from "
    "waterfall to agile approaches. Databases transitioned from "
    "hierarchical to relational and then to distributed NoSQL systems. "
    "Cloud computing transformed how organizations deploy infrastructure. "
    "Machine learning and artificial intelligence have become central "
    "to modern computing applications. "
)


def generate_needle_samples(
    tokenizer: Any,
    context_length: int = 4096,
    depths: list[float] | None = None,
) -> list[dict[str, Any]]:
    """
    Generate needle-in-haystack test samples.

    Inserts NEEDLE_FACT at various depth positions within a long haystack
    of irrelevant text, then tests if the model can retrieve the fact.

    Args:
        tokenizer: Tokenizer for measuring text length in tokens.
        context_length: Target context length in tokens.
        depths: List of depth positions (0.0 = start, 1.0 = end).

    Returns:
        List of samples with context, question, answer, and depth metadata.
    """
    if depths is None:
        depths = [0.0, 0.25, 0.5, 0.75, 1.0]

    # Build haystack to approximate target length
    filler_tokens = tokenizer.encode(HAYSTACK_FILLER, add_special_tokens=False)
    needle_tokens = tokenizer.encode(NEEDLE_FACT, add_special_tokens=False)
    filler_len = len(filler_tokens)
    target_filler_len = context_length - len(needle_tokens)

    # Repeat filler to reach target length
    n_repeats = max(1, target_filler_len // filler_len + 1)
    full_filler = HAYSTACK_FILLER * n_repeats

    # Tokenize and truncate to target length
    full_filler_tokens = tokenizer.encode(full_filler, add_special_tokens=False)
    full_filler_tokens = full_filler_tokens[:target_filler_len]

    samples: list[dict[str, Any]] = []
    for depth in depths:
        # Compute insertion position
        insert_pos_tokens = int(len(full_filler_tokens) * depth)

        # Build context: filler[:pos] + needle + filler[pos:]
        before = full_filler_tokens[:insert_pos_tokens]
        after = full_filler_tokens[insert_pos_tokens:]
        context_tokens = before + needle_tokens + after

        context = tokenizer.decode(context_tokens, skip_special_tokens=True)

        samples.append({
            "context": context,
            "question": NEEDLE_QUESTION,
            "answer": NEEDLE_ANSWER,
            "depth": depth,
            "context_length": len(context_tokens),
        })

    return samples


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_sample_evaluation(
    model: AdaMem,
    samples: list[dict[str, Any]],
    device: torch.device,
    max_gen_len: int = 256,
    max_context_len: int = 8192,
    chunk_size: int = 256,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """
    Run evaluation on a list of samples.

    For each sample, encodes the context, generates an answer, and computes
    metrics against the reference.

    Args:
        model: AdaMem model (should already be in .eval() mode).
        samples: List of dicts with context, question, answer fields.
        device: Device.
        max_gen_len: Maximum tokens to generate.
        max_context_len: Maximum context length in tokens.
        chunk_size: Chunk size for context encoding.

    Returns:
        Tuple of (aggregate_metrics, per_sample_results).
    """
    tokenizer = model.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    metrics = EvalMetrics()
    per_sample: list[dict[str, Any]] = []

    for i, sample in enumerate(samples):
        # Tokenize context
        context_token_ids = tokenizer.encode(
            sample["context"],
            add_special_tokens=False,
            max_length=max_context_len,
            truncation=True,
        )

        # Chunk context -> [N, P]
        ctx_ids, ctx_mask = chunk_token_ids(
            context_token_ids,
            chunk_size=chunk_size,
            pad_id=pad_id,
        )
        ctx_ids = ctx_ids.unsqueeze(0).to(device)      # [1, N, P]
        ctx_mask = ctx_mask.unsqueeze(0).to(device)     # [1, N, P]

        # Tokenize query
        query_token_ids = tokenizer.encode(
            sample["question"],
            add_special_tokens=False,
            max_length=512,
            truncation=True,
        )
        q_ids = torch.tensor([query_token_ids], dtype=torch.long, device=device)
        q_mask = torch.ones_like(q_ids)

        # Encode context (cacheable)
        coarse_memory = model.encode_context(ctx_ids, ctx_mask)

        # Generate
        output_ids = model.generate(
            context_ids=ctx_ids,
            context_mask=ctx_mask,
            query_ids=q_ids,
            query_mask=q_mask,
            coarse_memory=coarse_memory,
            max_new_tokens=max_gen_len,
            do_sample=False,
        )

        prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        reference = sample["answer"]

        metrics.add(prediction, reference)

        # Per-sample record
        record: dict[str, Any] = {
            "index": i,
            "question": sample["question"],
            "reference": reference,
            "prediction": prediction,
            "f1": compute_f1(prediction, reference),
            "em": compute_em(prediction, reference),
        }
        # Add ROUGE if applicable
        rouge = compute_rouge(prediction, reference)
        if rouge:
            record.update(rouge)
        # Add extra metadata (e.g., depth for needle test)
        for key in ("depth", "context_length", "subset"):
            if key in sample:
                record[key] = sample[key]

        per_sample.append(record)

        if (i + 1) % 50 == 0:
            logger.info("  Processed %d / %d samples", i + 1, len(samples))

    aggregate = metrics.compute(include_rouge=True)
    return aggregate, per_sample


# ---------------------------------------------------------------------------
# Single benchmark evaluation
# ---------------------------------------------------------------------------

def run_benchmark(
    model: AdaMem,
    benchmark_name: str,
    device: torch.device,
    output_dir: Path,
    max_samples: int | None = None,
    max_context_len: int = 8192,
) -> dict[str, Any]:
    """
    Evaluate a single benchmark and save results.

    Args:
        model: AdaMem model.
        benchmark_name: Name from BENCHMARK_CONFIGS.
        device: Device.
        output_dir: Directory to save results JSON.
        max_samples: Cap the number of samples.
        max_context_len: Maximum context length in tokens.

    Returns:
        Results dict with benchmark name, metrics, and per-sample predictions.
    """
    logger.info("=" * 60)
    logger.info("Evaluating benchmark: %s", benchmark_name)
    logger.info("=" * 60)

    bench_config = BENCHMARK_CONFIGS[benchmark_name]
    chunk_size = model.config.chunk_encoder.chunk_size

    start_time = time.time()

    # Load samples
    if bench_config.get("synthetic"):
        # Needle-in-haystack
        depths = [0.0, 0.25, 0.5, 0.75, 1.0]
        context_lengths = [2048, 4096, 8192]

        all_samples: list[dict[str, Any]] = []
        for ctx_len in context_lengths:
            if ctx_len > max_context_len:
                continue
            needle_samples = generate_needle_samples(
                tokenizer=model.tokenizer,
                context_length=ctx_len,
                depths=depths,
            )
            all_samples.extend(needle_samples)

        logger.info("  Generated %d needle-in-haystack samples", len(all_samples))
    else:
        all_samples = load_benchmark_samples(
            benchmark_name, bench_config, max_samples=max_samples
        )

    if not all_samples:
        logger.warning("  No samples loaded for %s. Skipping.", benchmark_name)
        return {
            "benchmark": benchmark_name,
            "metrics": {},
            "n_samples": 0,
            "per_sample": [],
        }

    # Run evaluation
    aggregate, per_sample = run_sample_evaluation(
        model=model,
        samples=all_samples,
        device=device,
        max_gen_len=bench_config.get("max_gen_len", 256),
        max_context_len=max_context_len,
        chunk_size=chunk_size,
    )

    elapsed = time.time() - start_time

    # Filter to requested metrics
    requested_metrics = bench_config.get("metrics", ["f1", "em"])
    filtered_metrics = {
        k: v for k, v in aggregate.items()
        if k in requested_metrics or k == "n"
    }

    results: dict[str, Any] = {
        "benchmark": benchmark_name,
        "n_samples": len(all_samples),
        "metrics": filtered_metrics,
        "elapsed_seconds": round(elapsed, 1),
        "per_sample": per_sample,
    }

    # For needle-in-haystack, add depth-wise breakdown
    if bench_config.get("synthetic"):
        depth_results: dict[str, dict[str, float]] = {}
        for record in per_sample:
            depth_key = f"depth_{record.get('depth', 0.0):.2f}"
            ctx_len_key = f"ctx_{record.get('context_length', 0)}"
            combined_key = f"{ctx_len_key}/{depth_key}"
            depth_results[combined_key] = {
                "em": record["em"],
                "f1": record["f1"],
            }
        results["depth_breakdown"] = depth_results

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{benchmark_name}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    split_suffix = bench_config.get("split", "test")
    legacy_output_file = output_dir / f"{benchmark_name}_{split_suffix}_results.json"
    with open(legacy_output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("  Results saved to %s and %s", output_file, legacy_output_file)

    return results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: list[dict[str, Any]]) -> None:
    """Print a formatted summary table of all benchmark results."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 80)

    # Header
    header = (
        f"{'Benchmark':<30} {'N':>6} {'F1':>8} {'EM':>8} "
        f"{'R-1':>8} {'R-L':>8} {'Time':>8}"
    )
    logger.info(header)
    logger.info("-" * 80)

    for result in all_results:
        name = result["benchmark"]
        n = result["n_samples"]
        m = result.get("metrics", {})

        f1_val = m.get("f1", float("nan"))
        em_val = m.get("em", float("nan"))
        r1_val = m.get("rouge1", float("nan"))
        rl_val = m.get("rougeL", float("nan"))
        elapsed = result.get("elapsed_seconds", 0.0)

        def fmt_metric(v: float) -> str:
            if v != v:  # NaN check
                return "   -"
            return f"{v:>7.3f}"

        row = (
            f"{name:<30} {n:>6} {fmt_metric(f1_val)} {fmt_metric(em_val)} "
            f"{fmt_metric(r1_val)} {fmt_metric(rl_val)} {elapsed:>7.1f}s"
        )
        logger.info(row)

    logger.info("=" * 80)

    # Print needle-in-haystack depth breakdown if present
    for result in all_results:
        if "depth_breakdown" in result:
            logger.info("")
            logger.info("Needle-in-Haystack depth breakdown:")
            logger.info(f"  {'Context/Depth':<30} {'EM':>8} {'F1':>8}")
            logger.info("  " + "-" * 48)
            for key, vals in sorted(result["depth_breakdown"].items()):
                logger.info(
                    f"  {key:<30} {vals['em']:>7.3f} {vals['f1']:>7.3f}"
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AdaMem comprehensive evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Benchmark groups:\n"
            "  A  Distributed fusion: longbench_multidoc, hotpotqa, musique\n"
            "  B  Exact recall: needle-in-haystack (synthetic)\n"
            "  C  Global understanding: longbench_summarization\n"
            "  D  Sparse lookup: longbench_singledoc\n"
            "\n"
            "Examples:\n"
            "  python step3_evaluate.py --checkpoint ckpt/ --benchmarks all\n"
            "  python step3_evaluate.py --checkpoint ckpt/ --benchmarks A B\n"
            "  python step3_evaluate.py --checkpoint ckpt/ --benchmarks hotpotqa needle-in-haystack\n"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint directory.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML (if not in checkpoint dir).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        help="Benchmark names, group letters (A/B/C/D), or 'all'. Default: all.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/",
        help="Directory to save result JSON files.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum samples per benchmark (for quick testing).",
    )
    parser.add_argument(
        "--max_context_len",
        type=int,
        default=8192,
        help="Maximum context length in tokens.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    args = parser.parse_args()

    # Setup
    seed_everything(args.seed)
    device = get_device()
    output_dir = Path(args.output_dir)

    # Resolve benchmark names
    benchmark_names = resolve_benchmark_names(args.benchmarks)
    logger.info("Benchmarks to evaluate: %s", benchmark_names)

    # Load model
    logger.info("Loading model from %s", args.checkpoint)
    model = load_model(args.checkpoint, device, config_path=args.config)
    logger.info("Model loaded on %s", device)

    # Run each benchmark
    all_results: list[dict[str, Any]] = []
    for bench_name in benchmark_names:
        if bench_name not in BENCHMARK_CONFIGS:
            logger.warning(
                "Benchmark '%s' not found in configs. Skipping.", bench_name
            )
            continue

        result = run_benchmark(
            model=model,
            benchmark_name=bench_name,
            device=device,
            output_dir=output_dir,
            max_samples=args.max_samples,
            max_context_len=args.max_context_len,
        )
        all_results.append(result)

    # Save combined results
    combined_file = output_dir / "all_results.json"
    combined = {
        "checkpoint": str(args.checkpoint),
        "benchmarks": [
            {k: v for k, v in r.items() if k != "per_sample"}
            for r in all_results
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(combined_file, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    logger.info("Combined results saved to %s", combined_file)

    # Print summary
    print_summary_table(all_results)


if __name__ == "__main__":
    main()
