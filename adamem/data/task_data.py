"""Phase 2 task fine-tuning dataset: QA-style long-context benchmarks."""

from __future__ import annotations

import json as _json
import logging
import zipfile
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import Dataset

from adamem.config import DataConfig, ModelConfig
from adamem.data.chunking import chunk_token_ids

# ---------------------------------------------------------------------------
# Registry for dataset format parsers
# ---------------------------------------------------------------------------
_FORMAT_REGISTRY: dict[str, Callable[..., list[dict[str, str]]]] = {}
logger = logging.getLogger(__name__)


def register_format(name: str) -> Callable:
    """Decorator to register a dataset format parser."""

    def wrapper(fn: Callable) -> Callable:
        _FORMAT_REGISTRY[name] = fn
        return fn

    return wrapper


def get_format_parser(name: str) -> Callable:
    """Retrieve a registered format parser by name."""
    if name not in _FORMAT_REGISTRY:
        raise ValueError(
            f"Unknown dataset format '{name}'. "
            f"Available: {list(_FORMAT_REGISTRY.keys())}"
        )
    return _FORMAT_REGISTRY[name]


def list_formats() -> list[str]:
    """Return names of all registered format parsers."""
    return list(_FORMAT_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Built-in format parsers
# ---------------------------------------------------------------------------
@register_format("longbench")
def parse_longbench(example: dict[str, Any]) -> dict[str, str]:
    """
    Parse a single example from zai-org/LongBench format.

    Expected fields: context, input (question), answers (list of strings).
    """
    context = example.get("context", "")
    question = example.get("input", "")
    # LongBench stores answers as a list; take the first one
    answers = example.get("answers", [])
    answer = answers[0] if answers else ""
    return {"context": context, "question": question, "answer": answer}


@register_format("qa_generic")
def parse_qa_generic(example: dict[str, Any]) -> dict[str, str]:
    """
    Parse a generic QA example with context/question/answer fields.

    Handles common field name variants.
    """
    context = (
        example.get("context")
        or example.get("passage")
        or example.get("document")
        or ""
    )
    question = (
        example.get("question")
        or example.get("input")
        or example.get("query")
        or ""
    )
    answer = (
        example.get("answer")
        or example.get("output")
        or example.get("response")
        or ""
    )
    # Handle list-valued answers
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    return {"context": context, "question": question, "answer": answer}


@register_format("hotpot_qa")
def parse_hotpot_qa(example: dict[str, Any]) -> dict[str, str]:
    """
    Parse a HotpotQA example.

    Context is a list of (title, sentence_list) pairs.
    """
    context_parts: list[str] = []
    raw_context = example.get("context", {})
    titles = raw_context.get("title", [])
    sentences_list = raw_context.get("sentences", [])
    for title, sentences in zip(titles, sentences_list):
        paragraph = " ".join(sentences)
        context_parts.append(f"{title}: {paragraph}")
    context = "\n\n".join(context_parts)

    question = example.get("question", "")
    answer = example.get("answer", "")
    return {"context": context, "question": question, "answer": answer}


@register_format("narrativeqa")
def parse_narrativeqa(example: dict[str, Any]) -> dict[str, str]:
    """
    Parse a NarrativeQA example.

    Uses document.summary as context (full text is too long for most setups).
    """
    doc = example.get("document", {})
    context = doc.get("summary", {}).get("text", "") if isinstance(doc, dict) else ""
    question = example.get("question", {})
    if isinstance(question, dict):
        question = question.get("text", "")
    answers = example.get("answers", [])
    if answers and isinstance(answers[0], dict):
        answer = answers[0].get("text", "")
    elif answers:
        answer = str(answers[0])
    else:
        answer = ""
    return {"context": context, "question": question, "answer": answer}


# ---------------------------------------------------------------------------
# Dataset format auto-detection
# ---------------------------------------------------------------------------
_DATASET_FORMAT_MAP: dict[str, str] = {
    "zai-org/LongBench": "longbench",
    "hotpot_qa": "hotpot_qa",
    "narrativeqa": "narrativeqa",
}

# Datasets that require loading specific subsets (config names)
_DATASET_SUBSETS: dict[str, list[str]] = {
    "zai-org/LongBench": [
        "hotpotqa",
        "2wikimqa",
        "musique",
        "multifieldqa_en",
        "qasper",
        "narrativeqa",
    ],
    "hotpot_qa": ["distractor"],
}

# Datasets stored as zip archives that need manual download + extraction
_ZIP_DATASETS: dict[str, str] = {
    "zai-org/LongBench": "data.zip",
}


def detect_format(dataset_name: str) -> str:
    """
    Auto-detect the format parser for a known dataset name.

    Falls back to 'qa_generic' for unknown datasets.
    """
    for key, fmt in _DATASET_FORMAT_MAP.items():
        if key in dataset_name:
            return fmt
    return "qa_generic"


# ---------------------------------------------------------------------------
# Answer-span extraction for contrastive loss
# ---------------------------------------------------------------------------
def find_answer_chunk_indices(
    context_ids: torch.Tensor,
    answer_ids: list[int],
) -> list[int]:
    """
    Find which context chunks contain (sub-sequences of) the answer tokens.

    This is used for contrastive learning in Phase 2: chunks that contain the
    answer are positive, others are negative.

    Uses a vectorized sliding-window substring match of answer token n-grams
    against each chunk. A chunk is considered a match if it contains a
    contiguous sub-sequence of at least ``min_match_len`` answer tokens.

    Args:
        context_ids: [N, P] — chunked context token IDs.
        answer_ids: Flat list of answer token IDs.

    Returns:
        List of chunk indices (0-based) that contain answer spans.
        Empty list if no matches found.
    """
    if len(answer_ids) == 0:
        return []

    N, P = context_ids.shape
    answer_t = torch.tensor(answer_ids, dtype=context_ids.dtype)
    answer_len = len(answer_ids)

    # Adaptive minimum match length: at least 3 tokens, at most the full answer
    min_match_len = min(max(3, answer_len // 4), answer_len)

    if min_match_len > P:
        return []

    # Vectorized: unfold chunks and answer into sliding windows
    # chunk_windows: [N, P - min_match_len + 1, min_match_len]
    chunk_windows = context_ids.unfold(1, min_match_len, 1)
    # answer_ngrams: [answer_len - min_match_len + 1, min_match_len]
    answer_ngrams = answer_t.unfold(0, min_match_len, 1)

    matching_chunks: list[int] = []
    for chunk_idx in range(N):
        windows = chunk_windows[chunk_idx]  # [W, L]
        # Broadcasting comparison: [W, 1, L] == [1, A, L] → [W, A, L]
        if (windows.unsqueeze(1) == answer_ngrams.unsqueeze(0)).all(dim=-1).any():
            matching_chunks.append(chunk_idx)

    return matching_chunks


# ---------------------------------------------------------------------------
# Zip-based dataset loading (for datasets with unsupported loading scripts)
# ---------------------------------------------------------------------------

def _load_longbench_from_zip(
    repo_id: str,
    subset: str,
) -> list[dict[str, Any]]:
    """Download data.zip from a LongBench repo and load a subset's JSONL."""
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download(repo_id, "data.zip", repo_type="dataset")
    jsonl_name = f"data/{subset}.jsonl"

    with zipfile.ZipFile(zip_path) as zf:
        if jsonl_name not in zf.namelist():
            raise FileNotFoundError(
                f"{jsonl_name} not found in {repo_id}/data.zip. "
                f"Available: {[n for n in zf.namelist() if n.endswith('.jsonl')]}"
            )
        with zf.open(jsonl_name) as f:
            return [_json.loads(line) for line in f]


# ---------------------------------------------------------------------------
# TaskDataset
# ---------------------------------------------------------------------------
class TaskDataset(Dataset):
    """
    Dataset for Phase 2 task fine-tuning on QA-style long-context benchmarks.

    Loads data from HuggingFace datasets, parses each example into
    (context, question, answer) using a registered format parser, then
    tokenizes and chunks for the AdaMem pipeline.

    Each sample returns:
        context_ids:     [N, P]   — chunked context token IDs
        context_mask:    [N, P]   — chunk masks
        query_ids:       [Lq]     — tokenized question
        query_mask:      [Lq]     — question attention mask
        decoder_input_ids: [Ld]   — question + teacher-forced answer tokens
        decoder_attention_mask: [Ld] — decoder prompt attention mask
        labels:          [Ld]     — masked targets aligned with decoder_input_ids
        answer_chunk_idx: list[int] — chunk indices containing the answer (for contrastive loss)
    """

    def __init__(
        self,
        dataset_name: str,
        tokenizer: Any,
        data_config: DataConfig,
        model_config: ModelConfig,
        split: str = "test",
        format_name: str | None = None,
        subset: str | None = None,
        max_samples: int | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_config = data_config
        self.model_config = model_config
        self.dataset_name = dataset_name

        self.chunk_size: int = model_config.chunk_encoder.chunk_size
        self.max_context_len: int = data_config.max_context_len
        self.max_query_len: int = data_config.max_query_len
        self.max_answer_len: int = data_config.max_answer_len

        self.pad_id: int = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

        # Determine format parser
        fmt = format_name or detect_format(dataset_name)
        self.format_parser = get_format_parser(fmt)

        # Load the dataset (non-streaming for random access)
        self.examples = self._load_dataset(
            dataset_name, split, subset, max_samples
        )

    def _load_dataset(
        self,
        dataset_name: str,
        split: str,
        subset: str | None,
        max_samples: int | None,
    ) -> list[dict[str, str]]:
        """Load and parse the dataset into a list of (context, question, answer) dicts."""
        from datasets import load_dataset

        # If no subset specified but the dataset requires subsets, load all of them
        subsets_to_load: list[str | None] = [subset]
        if subset is None and dataset_name in _DATASET_SUBSETS:
            subsets_to_load = _DATASET_SUBSETS[dataset_name]  # type: ignore[assignment]
            logger.info(
                "Dataset %s requires subsets; loading: %s",
                dataset_name, subsets_to_load,
            )

        split_candidates = [split]
        if split == "train":
            split_candidates.extend(["validation", "test"])
        elif split == "test":
            split_candidates.append("validation")

        examples: list[dict[str, str]] = []

        for sub in subsets_to_load:
            raw_items: list[dict[str, Any]] | None = None

            # Try standard datasets.load_dataset first
            kwargs: dict[str, Any] = {}
            if sub is not None:
                kwargs["name"] = sub

            for candidate_split in split_candidates:
                try:
                    raw_ds = load_dataset(dataset_name, split=candidate_split, **kwargs)
                    raw_items = list(raw_ds)
                    break
                except Exception:
                    pass

            # Fallback: load from zip archive (LongBench-style)
            if raw_items is None and dataset_name in _ZIP_DATASETS and sub is not None:
                try:
                    logger.info("Falling back to zip download for %s/%s", dataset_name, sub)
                    raw_items = _load_longbench_from_zip(dataset_name, sub)
                except Exception as exc:
                    logger.warning("Zip fallback failed for %s/%s: %s", dataset_name, sub, exc)

            if raw_items is None:
                label = f"{dataset_name}/{sub}" if sub else dataset_name
                logger.warning("Skipping %s: all loading methods failed", label)
                continue

            for item in raw_items:
                parsed = self.format_parser(item)
                if not parsed["context"] or not parsed["question"]:
                    continue
                examples.append(parsed)
                if max_samples is not None and len(examples) >= max_samples:
                    break

            if max_samples is not None and len(examples) >= max_samples:
                break

        if not examples:
            raise RuntimeError(
                f"Failed to load any data from {dataset_name} "
                f"(subsets={subsets_to_load}, splits={split_candidates})"
            )

        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        example = self.examples[idx]

        # Tokenize context
        context_token_ids = self.tokenizer.encode(
            example["context"],
            add_special_tokens=False,
            max_length=self.max_context_len,
            truncation=True,
        )

        # Chunk context
        context_ids, context_mask = chunk_token_ids(
            context_token_ids,
            chunk_size=self.chunk_size,
            pad_id=self.pad_id,
        )

        # Tokenize question -> query
        query_token_ids = self.tokenizer.encode(
            example["question"],
            add_special_tokens=False,
            max_length=self.max_query_len,
            truncation=True,
        )
        query_ids = torch.tensor(query_token_ids, dtype=torch.long)
        query_mask = torch.ones_like(query_ids, dtype=torch.bool)

        # Tokenize answer -> labels / teacher-forced decoder prompt
        answer_token_ids = self.tokenizer.encode(
            example["answer"],
            add_special_tokens=False,
            max_length=self.max_answer_len - 1,  # reserve 1 for EOS
            truncation=True,
        )

        # Append EOS so the model learns to stop after the answer
        eos_id = self.tokenizer.eos_token_id
        answer_token_ids_with_eos = answer_token_ids + [eos_id]

        decoder_input_ids = torch.tensor(
            query_token_ids + answer_token_ids_with_eos,
            dtype=torch.long,
        )
        decoder_attention_mask = torch.ones_like(decoder_input_ids, dtype=torch.bool)

        labels = torch.full(
            (len(query_token_ids) + len(answer_token_ids_with_eos),),
            fill_value=-100,
            dtype=torch.long,
        )
        if answer_token_ids_with_eos:
            labels[len(query_token_ids):] = torch.tensor(answer_token_ids_with_eos, dtype=torch.long)

        # Find which context chunks contain the answer (for contrastive loss)
        answer_chunk_idx = find_answer_chunk_indices(context_ids, answer_token_ids)

        return {
            "context_ids": context_ids,           # [N, P]
            "context_mask": context_mask,          # [N, P]
            "query_ids": query_ids,               # [Lq]
            "query_mask": query_mask,             # [Lq]
            "decoder_input_ids": decoder_input_ids,  # [Ld]
            "decoder_attention_mask": decoder_attention_mask,  # [Ld]
            "labels": labels,                     # [Ld]
            "answer_chunk_idx": answer_chunk_idx, # list[int]
        }


def build_task_collate_fn(
    summary_per_chunk: int,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """
    Build a collate function that also constructs ``positive_mask``.

    Args:
        summary_per_chunk: S — number of summary states per chunk produced
            by the ChunkEncoder.  Needed to expand chunk-level indices to
            memory-slot-level masks (each chunk maps to S contiguous slots).

    Returns:
        A collate callable suitable for ``torch.utils.data.DataLoader``.
    """
    S = summary_per_chunk

    def task_collate_fn(
        batch: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Collate a batch of task samples into padded tensors.

        Context chunks are padded along N (number of chunks).
        Query and label sequences are padded along the length dimension.
        ``positive_mask`` [B, M] is built from ``answer_chunk_idx`` using S.

        Returns:
            context_ids:           [B, N_max, P]
            context_mask:          [B, N_max, P]
            query_ids:             [B, Lq_max]
            query_mask:            [B, Lq_max]
            decoder_input_ids:     [B, Ld_max]
            decoder_attention_mask:[B, Ld_max]
            labels:                [B, Ld_max]
            positive_mask:         [B, M]  — binary mask for contrastive loss
        """
        max_n_chunks = max(s["context_ids"].shape[0] for s in batch)
        chunk_size = batch[0]["context_ids"].shape[1]
        max_query_len = max(s["query_ids"].shape[0] for s in batch)
        max_decoder_len = max(s["decoder_input_ids"].shape[0] for s in batch)

        B = len(batch)
        pad_id = 0  # safe default for token IDs
        M = max_n_chunks * S  # total memory slots

        context_ids = torch.full(
            (B, max_n_chunks, chunk_size), pad_id, dtype=torch.long
        )
        context_mask = torch.zeros(B, max_n_chunks, chunk_size, dtype=torch.bool)
        query_ids = torch.full((B, max_query_len), pad_id, dtype=torch.long)
        query_mask = torch.zeros(B, max_query_len, dtype=torch.bool)
        decoder_input_ids = torch.full((B, max_decoder_len), pad_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros(B, max_decoder_len, dtype=torch.bool)
        labels = torch.full((B, max_decoder_len), -100, dtype=torch.long)
        positive_mask = torch.zeros(B, M, dtype=torch.float)

        for i, sample in enumerate(batch):
            n = sample["context_ids"].shape[0]
            context_ids[i, :n] = sample["context_ids"]
            context_mask[i, :n] = sample["context_mask"]

            lq = sample["query_ids"].shape[0]
            query_ids[i, :lq] = sample["query_ids"]
            query_mask[i, :lq] = sample["query_mask"]

            ld = sample["decoder_input_ids"].shape[0]
            decoder_input_ids[i, :ld] = sample["decoder_input_ids"]
            decoder_attention_mask[i, :ld] = sample["decoder_attention_mask"]
            labels[i, :ld] = sample["labels"]

            # Expand chunk indices to memory slot indices (each chunk → S slots)
            for ci in sample["answer_chunk_idx"]:
                slot_start = ci * S
                slot_end = min(slot_start + S, M)
                positive_mask[i, slot_start:slot_end] = 1.0

        return {
            "context_ids": context_ids,
            "context_mask": context_mask,
            "query_ids": query_ids,
            "query_mask": query_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
            "positive_mask": positive_mask,
        }

    return task_collate_fn


# Backward-compatible alias with S=2 (default summary_per_chunk)
task_collate_fn = build_task_collate_fn(summary_per_chunk=2)
