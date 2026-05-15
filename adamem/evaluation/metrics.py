"""Evaluation metrics for AdaMem: F1, EM, ROUGE, and aggregate tracking."""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass, field


def normalize_answer(s: str) -> str:
    """Standard answer normalization: lowercase, remove articles/punctuation/extra whitespace."""
    s = s.lower()
    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # Remove punctuation
    s = s.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    s = " ".join(s.split())
    return s


def compute_f1(prediction: str, reference: str) -> float:
    """
    Token-level F1 score between prediction and reference.

    Both strings are normalized before comparison.
    Returns 0.0 if either side is empty after normalization.
    """
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_em(prediction: str, reference: str) -> float:
    """
    Exact match score (0.0 or 1.0).

    Both strings are normalized before comparison.
    """
    return float(normalize_answer(prediction) == normalize_answer(reference))


def compute_rouge(prediction: str, reference: str) -> dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F-measure scores.

    Requires the ``rouge_score`` package (pip install rouge-score).
    Falls back to an empty dict with a warning if the library is unavailable.
    """
    try:
        from rouge_score import rouge_scorer  # type: ignore[import-untyped]
    except ImportError:
        import warnings

        warnings.warn(
            "rouge_score is not installed. Install it with: "
            "pip install rouge-score   (or pip install adamem[eval])",
            stacklevel=2,
        )
        return {}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    }


@dataclass
class EvalMetrics:
    """
    Accumulates (prediction, reference) pairs and computes aggregate metrics.

    Usage::

        metrics = EvalMetrics()
        for pred, ref in zip(predictions, references):
            metrics.add(pred, ref)
        results = metrics.compute()
    """

    predictions: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)

    def add(self, prediction: str, reference: str) -> None:
        """Add a single prediction-reference pair."""
        self.predictions.append(prediction)
        self.references.append(reference)

    def add_batch(self, predictions: list[str], references: list[str]) -> None:
        """Add a batch of prediction-reference pairs."""
        assert len(predictions) == len(references), (
            f"Mismatched lengths: {len(predictions)} predictions vs {len(references)} references"
        )
        self.predictions.extend(predictions)
        self.references.extend(references)

    def compute(self, include_rouge: bool = True) -> dict[str, float]:
        """
        Compute aggregate metrics over all accumulated pairs.

        Returns:
            Dictionary with keys: f1, em, and optionally rouge1, rouge2, rougeL.
            Each value is the macro-average over all pairs.
        """
        n = len(self.predictions)
        if n == 0:
            return {"f1": 0.0, "em": 0.0, "n": 0}

        f1_scores = []
        em_scores = []
        rouge_scores: list[dict[str, float]] = []

        for pred, ref in zip(self.predictions, self.references):
            f1_scores.append(compute_f1(pred, ref))
            em_scores.append(compute_em(pred, ref))
            if include_rouge:
                rouge = compute_rouge(pred, ref)
                if rouge:
                    rouge_scores.append(rouge)

        results: dict[str, float] = {
            "f1": sum(f1_scores) / n,
            "em": sum(em_scores) / n,
            "n": float(n),
        }

        if rouge_scores:
            for key in rouge_scores[0]:
                results[key] = sum(r[key] for r in rouge_scores) / len(rouge_scores)

        return results

    def reset(self) -> None:
        """Clear all accumulated predictions and references."""
        self.predictions.clear()
        self.references.clear()

    def __len__(self) -> int:
        return len(self.predictions)
