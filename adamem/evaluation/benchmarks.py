"""Benchmark evaluation runner for AdaMem."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch

from adamem.evaluation.metrics import EvalMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Benchmark configuration registry
# ---------------------------------------------------------------------------
@dataclass
class BenchmarkConfig:
    """Configuration for a single benchmark dataset."""

    dataset_name: str
    context_field: str
    question_field: str
    answer_field: str
    metrics_list: list[str] = field(default_factory=lambda: ["f1", "em"])
    max_gen_len: int = 256
    # For HuggingFace datasets that need a subset/config name
    subset: str | None = None
    # If answer_field points to a list, use first element
    answer_is_list: bool = False


BENCHMARK_REGISTRY: dict[str, BenchmarkConfig] = {
    "longbench": BenchmarkConfig(
        dataset_name="zai-org/LongBench",
        subset="qasper",
        context_field="context",
        question_field="input",
        answer_field="answers",
        metrics_list=["f1", "em", "rouge1", "rougeL"],
        max_gen_len=256,
        answer_is_list=True,
    ),
    "hotpotqa": BenchmarkConfig(
        dataset_name="hotpot_qa",
        subset="distractor",
        context_field="context",
        question_field="question",
        answer_field="answer",
        metrics_list=["f1", "em"],
        max_gen_len=128,
    ),
    "narrativeqa": BenchmarkConfig(
        dataset_name="narrativeqa",
        subset=None,
        context_field="document",
        question_field="question",
        answer_field="answers",
        metrics_list=["f1", "rouge1", "rouge2", "rougeL"],
        max_gen_len=256,
        answer_is_list=True,
    ),
}


def list_benchmarks() -> list[str]:
    """Return names of all registered benchmarks."""
    return list(BENCHMARK_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def _load_benchmark_data(
    config: BenchmarkConfig,
    split: str = "test",
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """
    Load benchmark data via HuggingFace datasets.

    Returns a list of dicts with keys: context, question, answer.
    """
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError(
            "The `datasets` library is required for benchmark evaluation. "
            "Install it with: pip install datasets"
        )

    logger.info(
        "Loading benchmark %s (subset=%s, split=%s)",
        config.dataset_name,
        config.subset,
        split,
    )

    kwargs: dict[str, Any] = {}
    if config.subset is not None:
        kwargs["name"] = config.subset

    try:
        ds = load_dataset(config.dataset_name, split=split, **kwargs)
    except Exception as e:
        logger.warning(
            "Failed to load dataset %s/%s: %s. Returning empty dataset.",
            config.dataset_name,
            config.subset,
            e,
        )
        return []

    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    samples = []
    for item in ds:
        # Extract context — handle nested structures
        context = _extract_field(item, config.context_field)
        question = _extract_field(item, config.question_field)
        answer = _extract_field(item, config.answer_field)

        # If answer is a list, take the first element for primary evaluation
        if config.answer_is_list and isinstance(answer, list):
            answer = answer[0] if answer else ""

        # Ensure strings
        if isinstance(context, list):
            # Some datasets (e.g., HotpotQA) have context as list of paragraphs
            context = " ".join(
                str(c) if not isinstance(c, list) else " ".join(str(s) for s in c)
                for c in context
            )

        samples.append({
            "context": str(context),
            "question": str(question),
            "answer": str(answer),
        })

    return samples


def _extract_field(item: dict, field_path: str) -> Any:
    """Extract a possibly nested field from a dict (supports dot notation)."""
    parts = field_path.split(".")
    value = item
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part, "")
        else:
            return ""
    return value


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
class BenchmarkRunner:
    """
    Run benchmark evaluations on an AdaMem model.

    Usage::

        runner = BenchmarkRunner(model)
        results = runner.run("hotpotqa", split="validation", max_samples=100)
        print(results)
    """

    def __init__(
        self,
        model: Any,  # AdaMem model instance
        device: torch.device | str | None = None,
    ):
        self.model = model
        if device is None:
            device = next(model.parameters()).device
        self.device = torch.device(device)

    def run(
        self,
        benchmark_name: str,
        split: str = "test",
        max_samples: int | None = None,
        batch_size: int = 1,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        """
        Run evaluation on a benchmark.

        Args:
            benchmark_name: Key in BENCHMARK_REGISTRY (e.g., "hotpotqa").
            split: Dataset split to use.
            max_samples: Cap the number of samples.
            batch_size: Batch size for generation (currently only 1 supported).
            max_new_tokens: Override max generation length.

        Returns:
            Dictionary with keys: benchmark, split, n_samples, metrics.
        """
        benchmark_name = benchmark_name.lower()
        if benchmark_name not in BENCHMARK_REGISTRY:
            raise ValueError(
                f"Unknown benchmark '{benchmark_name}'. "
                f"Available: {list_benchmarks()}"
            )

        config = BENCHMARK_REGISTRY[benchmark_name]
        gen_len = max_new_tokens or config.max_gen_len

        # Load data
        samples = _load_benchmark_data(config, split=split, max_samples=max_samples)
        if not samples:
            logger.warning(
                "No samples loaded for %s/%s. Returning empty results.",
                benchmark_name,
                split,
            )
            return {
                "benchmark": benchmark_name,
                "split": split,
                "n_samples": 0,
                "metrics": {},
            }

        logger.info("Running %d samples on %s", len(samples), benchmark_name)

        # Run generation and scoring
        scoring = EvalMetrics()
        include_rouge = any("rouge" in m for m in config.metrics_list)

        self.model.eval()
        tokenizer = self.model.tokenizer

        for i, sample in enumerate(samples):
            context = sample["context"]
            question = sample["question"]
            reference = sample["answer"]

            # Tokenize
            context_enc = tokenizer(
                context,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
                padding=True,
            )
            query_enc = tokenizer(
                question,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )

            context_ids = context_enc["input_ids"].to(self.device)
            context_mask = context_enc["attention_mask"].to(self.device)
            query_ids = query_enc["input_ids"].to(self.device)
            query_mask = query_enc["attention_mask"].to(self.device)

            # Generate
            with torch.no_grad():
                output_ids = self.model.generate(
                    context_ids=context_ids,
                    context_mask=context_mask,
                    query_ids=query_ids,
                    query_mask=query_mask,
                    max_new_tokens=gen_len,
                    do_sample=False,
                )

            prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            scoring.add(prediction, reference)

            if (i + 1) % 50 == 0:
                logger.info("  Processed %d / %d samples", i + 1, len(samples))

        # Compute aggregate metrics
        all_metrics = scoring.compute(include_rouge=include_rouge)

        # Filter to only the requested metrics
        filtered = {k: v for k, v in all_metrics.items() if k in config.metrics_list or k == "n"}

        return {
            "benchmark": benchmark_name,
            "split": split,
            "n_samples": len(samples),
            "metrics": filtered,
        }
