#!/usr/bin/env python3
"""
Baseline implementations for comparison with AdaMem.

Baselines:
    1. full_context  - Feed entire context + query to LLM (quality upper bound)
    2. truncation    - Keep last N tokens that fit in LLM context window
    3. rag_bm25      - BM25 retrieval over context chunks, top-k fed to LLM
    4. summary       - LLM summarizes context first, then answers from summary

Usage:
    python experiments/step5_baselines.py \
        --baseline full_context \
        --benchmark longbench \
        --output_dir results/baselines/

    python experiments/step5_baselines.py \
        --baseline all \
        --benchmark longbench \
        --output_dir results/baselines/ \
        --max_samples 200

    python experiments/step5_baselines.py \
        --baseline rag_bm25 \
        --benchmark hotpotqa \
        --output_dir results/baselines/ \
        --rag_top_k 10
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.data.task_data import get_format_parser
from adamem.evaluation.metrics import EvalMetrics, compute_em, compute_f1, compute_rouge
from adamem.utils.misc import get_device, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("step5_baselines")


ALL_BASELINE_NAMES = ["full_context", "truncation", "rag_bm25", "summary"]

# Benchmark configs (same structure as step3 for consistency)
BENCHMARK_CONFIGS: dict[str, dict[str, Any]] = {
    "longbench": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["qasper"],
        "format": "longbench",
        "metrics": ["f1", "em", "rouge1", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
    "longbench_multidoc": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["qasper", "multifieldqa_en", "2wikimqa"],
        "format": "longbench",
        "metrics": ["f1", "em", "rouge1", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
    "longbench_singledoc": {
        "dataset_name": "zai-org/LongBench",
        "subsets": ["narrativeqa", "qasper"],
        "format": "longbench",
        "metrics": ["f1", "em", "rougeL"],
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
    "narrativeqa": {
        "dataset_name": "narrativeqa",
        "subsets": [None],
        "format": "narrativeqa",
        "metrics": ["f1", "rouge1", "rouge2", "rougeL"],
        "max_gen_len": 256,
        "split": "test",
    },
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_benchmark_samples(
    benchmark_name: str,
    max_samples: int | None = None,
) -> list[dict[str, str]]:
    """Load samples for a benchmark, returning list of (context, question, answer) dicts."""
    if benchmark_name not in BENCHMARK_CONFIGS:
        raise ValueError(
            f"Unknown benchmark '{benchmark_name}'. "
            f"Available: {list(BENCHMARK_CONFIGS.keys())}"
        )

    config = BENCHMARK_CONFIGS[benchmark_name]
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
            if not parsed["context"] or not parsed["question"]:
                continue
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
# LLM wrapper for generation
# ---------------------------------------------------------------------------

class LLMWrapper:
    """Thin wrapper around a HuggingFace causal LM for text generation."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_model_len: int = 4096,
    ):
        self.model_name = model_name
        self.device = device
        self.max_model_len = max_model_len

        logger.info("Loading LLM: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        max_input_tokens: int | None = None,
    ) -> str:
        """
        Generate text from a prompt.

        Args:
            prompt: Input text prompt.
            max_new_tokens: Maximum tokens to generate.
            max_input_tokens: Truncate input to this many tokens.
                If None, uses max_model_len - max_new_tokens.

        Returns:
            Generated text (excluding the prompt).
        """
        if max_input_tokens is None:
            max_input_tokens = self.max_model_len - max_new_tokens

        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        output_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,
        )

        # Extract only the generated tokens (after the prompt)
        generated_ids = output_ids[0, input_ids.shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# BM25 implementation (no external dependencies)
# ---------------------------------------------------------------------------

def _tokenize_for_bm25(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def bm25_score_chunks(
    chunks: list[str],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """
    Compute BM25 scores for a list of text chunks against a query.

    Implements the standard Okapi BM25 scoring function using TF-IDF
    principles without any external dependencies.

    Args:
        chunks: List of text chunks.
        query: Query string.
        k1: Term frequency saturation parameter.
        b: Length normalization parameter.

    Returns:
        List of BM25 scores, one per chunk.
    """
    if not chunks:
        return []

    # Tokenize
    chunk_tokens = [_tokenize_for_bm25(c) for c in chunks]
    query_tokens = _tokenize_for_bm25(query)

    N = len(chunks)
    avg_dl = sum(len(ct) for ct in chunk_tokens) / max(N, 1)

    # Document frequency for each query term
    df: dict[str, int] = {}
    for qt in query_tokens:
        count = sum(1 for ct in chunk_tokens if qt in ct)
        df[qt] = count

    scores: list[float] = []
    for ct in chunk_tokens:
        dl = len(ct)
        tf_map = Counter(ct)
        score = 0.0
        for qt in query_tokens:
            if qt not in tf_map:
                continue
            tf = tf_map[qt]
            idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * dl / max(avg_dl, 1e-6))
            score += idf * numerator / denominator
        scores.append(score)

    return scores


# ---------------------------------------------------------------------------
# Baseline implementations
# ---------------------------------------------------------------------------

def run_full_context_baseline(
    llm: LLMWrapper,
    samples: list[dict[str, str]],
    max_gen_len: int = 256,
) -> tuple[list[str], list[str]]:
    """
    Full-context baseline: feed entire context + query to LLM.
    Truncates to LLM's max context if needed.
    """
    predictions: list[str] = []
    references: list[str] = []

    for i, sample in enumerate(samples):
        prompt = (
            f"Context: {sample['context']}\n\n"
            f"Question: {sample['question']}\n\n"
            f"Answer:"
        )
        prediction = llm.generate_text(prompt, max_new_tokens=max_gen_len)
        predictions.append(prediction)
        references.append(sample["answer"])

        if (i + 1) % 50 == 0:
            logger.info("  full_context: processed %d / %d", i + 1, len(samples))

    return predictions, references


def run_truncation_baseline(
    llm: LLMWrapper,
    samples: list[dict[str, str]],
    max_gen_len: int = 256,
) -> tuple[list[str], list[str]]:
    """
    Truncation baseline: keep only the last N tokens of context that fit.
    Standard "recency bias" baseline.
    """
    predictions: list[str] = []
    references: list[str] = []

    # Reserve tokens for the prompt template and query
    query_budget = 512  # max tokens for question + template
    context_budget = llm.max_model_len - max_gen_len - query_budget

    for i, sample in enumerate(samples):
        # Tokenize context and keep only the tail that fits
        context_ids = llm.tokenizer.encode(
            sample["context"],
            add_special_tokens=False,
        )
        if len(context_ids) > context_budget:
            context_ids = context_ids[-context_budget:]
        truncated_context = llm.tokenizer.decode(
            context_ids, skip_special_tokens=True
        )

        prompt = (
            f"Context: {truncated_context}\n\n"
            f"Question: {sample['question']}\n\n"
            f"Answer:"
        )
        prediction = llm.generate_text(prompt, max_new_tokens=max_gen_len)
        predictions.append(prediction)
        references.append(sample["answer"])

        if (i + 1) % 50 == 0:
            logger.info("  truncation: processed %d / %d", i + 1, len(samples))

    return predictions, references


def run_rag_bm25_baseline(
    llm: LLMWrapper,
    samples: list[dict[str, str]],
    max_gen_len: int = 256,
    chunk_size: int = 256,
    top_k: int = 5,
) -> tuple[list[str], list[str]]:
    """
    BM25 retrieval baseline: split context into chunks, score by BM25,
    select top-k, concatenate and feed to LLM.
    """
    predictions: list[str] = []
    references: list[str] = []

    for i, sample in enumerate(samples):
        context = sample["context"]
        question = sample["question"]

        # Split context into chunks of approximately chunk_size tokens
        context_ids = llm.tokenizer.encode(context, add_special_tokens=False)
        text_chunks: list[str] = []
        for start in range(0, len(context_ids), chunk_size):
            chunk_ids = context_ids[start : start + chunk_size]
            chunk_text = llm.tokenizer.decode(
                chunk_ids, skip_special_tokens=True
            )
            if chunk_text.strip():
                text_chunks.append(chunk_text)

        if not text_chunks:
            text_chunks = [context[:1000]]

        # Score chunks with BM25
        scores = bm25_score_chunks(text_chunks, question)

        # Select top-k chunks
        k = min(top_k, len(text_chunks))
        scored_chunks = sorted(
            zip(scores, range(len(text_chunks)), text_chunks),
            key=lambda x: x[0],
            reverse=True,
        )
        # Re-sort selected chunks by original position for coherent reading
        selected = sorted(scored_chunks[:k], key=lambda x: x[1])
        retrieved_context = "\n\n".join(chunk for _, _, chunk in selected)

        prompt = (
            f"Context (retrieved passages):\n{retrieved_context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        prediction = llm.generate_text(prompt, max_new_tokens=max_gen_len)
        predictions.append(prediction)
        references.append(sample["answer"])

        if (i + 1) % 50 == 0:
            logger.info("  rag_bm25: processed %d / %d", i + 1, len(samples))

    return predictions, references


def run_summary_baseline(
    llm: LLMWrapper,
    samples: list[dict[str, str]],
    max_gen_len: int = 256,
    summary_max_tokens: int = 512,
) -> tuple[list[str], list[str]]:
    """
    Summary baseline: summarize the context first, then answer from summary.
    Uses the same LLM for both summarization and answering.
    """
    predictions: list[str] = []
    references: list[str] = []

    for i, sample in enumerate(samples):
        context = sample["context"]
        question = sample["question"]

        # Step 1: Summarize the context
        summary_prompt = (
            f"Please provide a comprehensive summary of the following text:\n\n"
            f"{context}\n\n"
            f"Summary:"
        )
        summary = llm.generate_text(
            summary_prompt, max_new_tokens=summary_max_tokens
        )

        # Step 2: Answer the question using the summary
        answer_prompt = (
            f"Context: {summary}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        prediction = llm.generate_text(answer_prompt, max_new_tokens=max_gen_len)
        predictions.append(prediction)
        references.append(sample["answer"])

        if (i + 1) % 50 == 0:
            logger.info("  summary: processed %d / %d", i + 1, len(samples))

    return predictions, references


# ---------------------------------------------------------------------------
# Common metrics computation and saving
# ---------------------------------------------------------------------------

def compute_metrics_and_save(
    predictions: list[str],
    references: list[str],
    samples: list[dict[str, str]],
    baseline_name: str,
    benchmark_name: str,
    output_dir: Path,
    requested_metrics: list[str],
    elapsed: float,
) -> dict[str, Any]:
    """
    Compute metrics, format results, and save to JSON.

    Shared across all baselines for consistent output format.

    Args:
        predictions: Generated answers.
        references: Gold answers.
        samples: Original samples (for per-sample records).
        baseline_name: Name of the baseline method.
        benchmark_name: Name of the benchmark.
        output_dir: Output directory for JSON files.
        requested_metrics: List of metric names to include.
        elapsed: Elapsed time in seconds.

    Returns:
        Results dict.
    """
    metrics = EvalMetrics()
    metrics.add_batch(predictions, references)
    aggregate = metrics.compute(include_rouge=True)

    # Filter to requested metrics
    filtered = {
        k: v for k, v in aggregate.items()
        if k in requested_metrics or k == "n"
    }

    # Per-sample results
    per_sample: list[dict[str, Any]] = []
    for idx, (pred, ref, sample) in enumerate(zip(predictions, references, samples)):
        record: dict[str, Any] = {
            "index": idx,
            "question": sample["question"],
            "reference": ref,
            "prediction": pred,
            "f1": compute_f1(pred, ref),
            "em": compute_em(pred, ref),
        }
        rouge = compute_rouge(pred, ref)
        if rouge:
            record.update(rouge)
        per_sample.append(record)

    results: dict[str, Any] = {
        "baseline": baseline_name,
        "benchmark": benchmark_name,
        "n_samples": len(predictions),
        "metrics": filtered,
        "elapsed_seconds": round(elapsed, 1),
        "per_sample": per_sample,
    }

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{baseline_name}_{benchmark_name}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_file)

    return results


# ---------------------------------------------------------------------------
# Baseline runner
# ---------------------------------------------------------------------------

def run_baseline(
    baseline_name: str,
    benchmark_name: str,
    llm: LLMWrapper,
    output_dir: Path,
    max_samples: int | None = None,
    rag_top_k: int = 5,
    rag_chunk_size: int = 256,
    summary_max_tokens: int = 512,
) -> dict[str, Any]:
    """
    Run a single baseline on a single benchmark.

    Args:
        baseline_name: One of: full_context, truncation, rag_bm25, summary.
        benchmark_name: Key from BENCHMARK_CONFIGS.
        llm: LLMWrapper instance.
        output_dir: Output directory.
        max_samples: Cap on number of samples.
        rag_top_k: Number of chunks to retrieve for BM25 baseline.
        rag_chunk_size: Token chunk size for BM25 baseline.
        summary_max_tokens: Max tokens for the summary in the summary baseline.

    Returns:
        Results dict.
    """
    logger.info("=" * 60)
    logger.info("Baseline: %s | Benchmark: %s", baseline_name, benchmark_name)
    logger.info("=" * 60)

    # Load data
    samples = load_benchmark_samples(benchmark_name, max_samples=max_samples)
    if not samples:
        logger.warning("No samples loaded. Skipping.")
        return {
            "baseline": baseline_name,
            "benchmark": benchmark_name,
            "n_samples": 0,
            "metrics": {},
            "per_sample": [],
        }

    bench_config = BENCHMARK_CONFIGS[benchmark_name]
    max_gen_len = bench_config.get("max_gen_len", 256)
    requested_metrics = bench_config.get("metrics", ["f1", "em"])

    start_time = time.time()

    # Run the appropriate baseline
    if baseline_name == "full_context":
        predictions, references = run_full_context_baseline(
            llm, samples, max_gen_len=max_gen_len
        )
    elif baseline_name == "truncation":
        predictions, references = run_truncation_baseline(
            llm, samples, max_gen_len=max_gen_len
        )
    elif baseline_name == "rag_bm25":
        predictions, references = run_rag_bm25_baseline(
            llm, samples,
            max_gen_len=max_gen_len,
            chunk_size=rag_chunk_size,
            top_k=rag_top_k,
        )
    elif baseline_name == "summary":
        predictions, references = run_summary_baseline(
            llm, samples,
            max_gen_len=max_gen_len,
            summary_max_tokens=summary_max_tokens,
        )
    else:
        raise ValueError(
            f"Unknown baseline '{baseline_name}'. "
            f"Available: {ALL_BASELINE_NAMES}"
        )

    elapsed = time.time() - start_time

    # Compute metrics and save
    results = compute_metrics_and_save(
        predictions=predictions,
        references=references,
        samples=samples,
        baseline_name=baseline_name,
        benchmark_name=benchmark_name,
        output_dir=output_dir,
        requested_metrics=requested_metrics,
        elapsed=elapsed,
    )

    return results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(all_results: list[dict[str, Any]]) -> None:
    """Print a formatted summary table of all baseline results."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("BASELINE RESULTS SUMMARY")
    logger.info("=" * 80)

    header = (
        f"{'Baseline':<18} {'Benchmark':<16} {'N':>6} {'F1':>8} "
        f"{'EM':>8} {'R-1':>8} {'R-L':>8} {'Time':>8}"
    )
    logger.info(header)
    logger.info("-" * 80)

    for result in all_results:
        baseline = result.get("baseline", "")
        benchmark = result.get("benchmark", "")
        n = result.get("n_samples", 0)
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
            f"{baseline:<18} {benchmark:<16} {n:>6} {fmt_metric(f1_val)} "
            f"{fmt_metric(em_val)} {fmt_metric(r1_val)} {fmt_metric(rl_val)} "
            f"{elapsed:>7.1f}s"
        )
        logger.info(row)

    logger.info("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AdaMem baselines for comparison",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Baselines:\n"
            "  full_context  Feed entire context + query to LLM (quality upper bound)\n"
            "  truncation    Keep last N tokens that fit in context window\n"
            "  rag_bm25      BM25 retrieval over context chunks, top-k to LLM\n"
            "  summary       Summarize context first, then answer from summary\n"
            "\n"
            "Available benchmarks: "
            + ", ".join(BENCHMARK_CONFIGS.keys())
            + "\n"
        ),
    )
    parser.add_argument(
        "--baseline",
        type=str,
        required=True,
        help="Baseline name or 'all'.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        help="Benchmark name to run on.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/baselines/",
        help="Directory to save result JSON files.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-0.5B",
        help="LLM model name/path (should match AdaMem's base LLM).",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=4096,
        help="Maximum context length for the LLM.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum samples to process.",
    )
    parser.add_argument(
        "--rag_top_k",
        type=int,
        default=5,
        help="Number of chunks to retrieve for BM25 baseline.",
    )
    parser.add_argument(
        "--rag_chunk_size",
        type=int,
        default=256,
        help="Chunk size in tokens for BM25 baseline.",
    )
    parser.add_argument(
        "--summary_max_tokens",
        type=int,
        default=512,
        help="Max tokens for the summary in the summary baseline.",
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

    # Validate benchmark
    if args.benchmark not in BENCHMARK_CONFIGS:
        logger.error(
            "Unknown benchmark '%s'. Available: %s",
            args.benchmark,
            list(BENCHMARK_CONFIGS.keys()),
        )
        return

    # Resolve baseline names
    if args.baseline.lower() == "all":
        baseline_names = list(ALL_BASELINE_NAMES)
    else:
        baseline_names = [args.baseline]
        for name in baseline_names:
            if name not in ALL_BASELINE_NAMES:
                logger.error(
                    "Unknown baseline '%s'. Available: %s",
                    name,
                    ALL_BASELINE_NAMES,
                )
                return

    # Load LLM (shared across baselines)
    llm = LLMWrapper(
        model_name=args.model_name,
        device=device,
        max_model_len=args.max_model_len,
    )

    # Run baselines
    all_results: list[dict[str, Any]] = []
    for baseline_name in baseline_names:
        result = run_baseline(
            baseline_name=baseline_name,
            benchmark_name=args.benchmark,
            llm=llm,
            output_dir=output_dir,
            max_samples=args.max_samples,
            rag_top_k=args.rag_top_k,
            rag_chunk_size=args.rag_chunk_size,
            summary_max_tokens=args.summary_max_tokens,
        )
        all_results.append(result)

    # Save combined results
    combined_file = output_dir / f"combined_{args.benchmark}.json"
    combined = {
        "model": args.model_name,
        "benchmark": args.benchmark,
        "baselines": [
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
