"""Phase 1 pretraining dataset: long-text continuation over streaming corpora."""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch.utils.data import IterableDataset

from adamem.config import DataConfig, ModelConfig
from adamem.data.chunking import chunk_token_ids


class PretrainingDataset(IterableDataset):
    """
    Streaming dataset for Phase 1 memory pretraining.

    Wraps a HuggingFace streaming dataset (e.g., FineWeb) and produces samples
    structured for the continuation objective:

        long text -> tokenize -> split into [context | continuation]

    The context portion is chunked for the ChunkEncoder (Stage A).
    The continuation portion provides:
      - query_ids: prefix of the continuation (fed as the query to the resampler)
      - labels: shifted continuation tokens (target for L_continuation)

    Each yielded sample is a dict:
        context_ids: [N, P]   — chunked context token IDs
        context_mask: [N, P]  — chunk-level attention mask
        query_ids: [Lq]       — continuation prefix (query for resampler)
        query_mask: [Lq]      — attention mask for query
        labels: [Lq]          — target token IDs (shifted, with -100 for ignored)
    """

    def __init__(
        self,
        tokenizer: Any,
        data_config: DataConfig,
        model_config: ModelConfig,
        split: str = "train",
        seed: int = 42,
        max_samples: int | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_config = data_config
        self.model_config = model_config
        self.split = split
        self.seed = seed
        self.max_samples = max_samples

        self.chunk_size: int = model_config.chunk_encoder.chunk_size
        self.max_context_len: int = data_config.max_context_len
        self.max_query_len: int = data_config.max_query_len

        # Minimum document length: need at least 1 chunk of context + some continuation
        self.min_doc_tokens: int = self.chunk_size + self.max_query_len

        self.pad_id: int = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    def _load_streaming_dataset(self) -> Any:
        """Lazily load the HuggingFace dataset (local or streaming)."""
        from datasets import load_dataset

        local_path = self.data_config.pretrain_local_path
        if local_path:
            # Load from pre-downloaded local parquet files
            ds = load_dataset(
                "parquet",
                data_files=f"{local_path}/**/*.parquet",
                split="train",
                streaming=True,
            )
        else:
            ds = load_dataset(
                self.data_config.pretrain_dataset,
                name=self.data_config.pretrain_subset,
                split=self.split,
                streaming=True,
            )
        buf = min(1_000, self.max_samples) if self.max_samples else 1_000
        ds = ds.shuffle(seed=self.seed, buffer_size=buf)
        return ds

    def _process_text(self, text: str) -> dict[str, torch.Tensor] | None:
        """
        Tokenize a long text and split into context + continuation.

        Returns None if the document is too short.
        """
        max_total = self.max_context_len + self.max_query_len
        token_ids = self.tokenizer.encode(
            text, add_special_tokens=False,
            max_length=max_total, truncation=True,
        )

        if len(token_ids) < self.min_doc_tokens:
            return None

        # Split: context is everything except the last max_query_len tokens
        split_point = len(token_ids) - self.max_query_len
        # Ensure context is at least 1 chunk
        split_point = max(split_point, self.chunk_size)
        # Ensure continuation has at least some tokens
        if split_point >= len(token_ids) - 1:
            return None

        context_token_ids = token_ids[:split_point]
        continuation_token_ids = token_ids[split_point:]

        # Chunk the context
        context_ids, context_mask = chunk_token_ids(
            context_token_ids,
            chunk_size=self.chunk_size,
            pad_id=self.pad_id,
        )

        # Continuation -> query_ids (input) and labels (target)
        # query_ids is the continuation tokens (teacher-forced input)
        # labels is the same sequence shifted by 1 (predict next token)
        continuation_t = torch.tensor(continuation_token_ids, dtype=torch.long)
        query_ids = continuation_t  # [Lq]
        query_mask = torch.ones_like(query_ids, dtype=torch.bool)

        # Labels: unshifted — ContinuationLoss handles the shift internally.
        # (Aligning with Phase 2 convention where labels are positionally
        # matched to decoder_input_ids and the loss applies the standard
        # next-token shift: logits[i] → labels[i+1].)
        labels = query_ids.clone()

        return {
            "context_ids": context_ids,      # [N, P]
            "context_mask": context_mask,     # [N, P]
            "query_ids": query_ids,           # [Lq]
            "query_mask": query_mask,         # [Lq]
            "labels": labels,                 # [Lq]
        }

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        ds = self._load_streaming_dataset()
        count = 0

        for example in ds:
            if self.max_samples is not None and count >= self.max_samples:
                break

            # FineWeb uses "text" field; fall back to "content"
            text = example.get("text") or example.get("content", "")
            if not text:
                continue

            sample = self._process_text(text)
            if sample is not None:
                count += 1
                yield sample


def pretraining_collate_fn(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """
    Collate a batch of pretraining samples into padded tensors.

    Context chunks are padded along the N (number of chunks) dimension.
    Query sequences are padded along the length dimension.

    Returns:
        context_ids:  [B, N_max, P] — padded chunk IDs
        context_mask: [B, N_max, P] — chunk masks (False for padding chunks)
        query_ids:    [B, Lq_max]   — padded query IDs
        query_mask:   [B, Lq_max]   — query attention mask
        labels:       [B, Lq_max]   — padded labels (-100 for padding)
    """
    # Determine max dimensions
    max_n_chunks = max(s["context_ids"].shape[0] for s in batch)
    chunk_size = batch[0]["context_ids"].shape[1]
    max_query_len = max(s["query_ids"].shape[0] for s in batch)

    B = len(batch)

    # Use the first sample's padding to infer pad_id
    # (context_ids where mask is False contains pad_id)
    pad_id = 0  # safe default

    context_ids = torch.full(
        (B, max_n_chunks, chunk_size), pad_id, dtype=torch.long
    )
    context_mask = torch.zeros(B, max_n_chunks, chunk_size, dtype=torch.bool)
    query_ids = torch.full((B, max_query_len), pad_id, dtype=torch.long)
    query_mask = torch.zeros(B, max_query_len, dtype=torch.bool)
    labels = torch.full((B, max_query_len), -100, dtype=torch.long)

    for i, sample in enumerate(batch):
        n = sample["context_ids"].shape[0]
        context_ids[i, :n] = sample["context_ids"]
        context_mask[i, :n] = sample["context_mask"]

        lq = sample["query_ids"].shape[0]
        query_ids[i, :lq] = sample["query_ids"]
        query_mask[i, :lq] = sample["query_mask"]
        labels[i, :lq] = sample["labels"]

    return {
        "context_ids": context_ids,
        "context_mask": context_mask,
        "query_ids": query_ids,
        "query_mask": query_mask,
        "labels": labels,
    }
