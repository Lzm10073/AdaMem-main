"""Text chunking utilities for splitting token sequences into fixed-size chunks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


DEFAULT_CHUNK_SIZE = 256


def chunk_token_ids(
    token_ids: list[int] | torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Split a flat sequence of token IDs into fixed-size chunks with padding.

    Args:
        token_ids: 1-D sequence of token IDs (list or tensor).
        chunk_size: Number of tokens per chunk (P).
        pad_id: Token ID used to pad the last chunk if it is shorter than chunk_size.

    Returns:
        chunk_ids: [N, P] — token IDs arranged into N chunks of P tokens.
        chunk_mask: [N, P] — boolean mask; True for real tokens, False for padding.
    """
    if isinstance(token_ids, list):
        token_ids = torch.tensor(token_ids, dtype=torch.long)
    elif not isinstance(token_ids, torch.Tensor):
        raise TypeError(f"Expected list or Tensor, got {type(token_ids)}")

    token_ids = token_ids.flatten()
    total_len = token_ids.shape[0]

    if total_len == 0:
        # Edge case: empty input → single padded chunk
        chunk_ids = torch.full((1, chunk_size), pad_id, dtype=torch.long)
        chunk_mask = torch.zeros(1, chunk_size, dtype=torch.bool)
        return chunk_ids, chunk_mask

    # Compute padding needed to make length a multiple of chunk_size
    pad_len = (chunk_size - total_len % chunk_size) % chunk_size
    n_chunks = (total_len + pad_len) // chunk_size

    # Build mask before padding
    mask = torch.ones(total_len + pad_len, dtype=torch.bool)
    if pad_len > 0:
        token_ids = torch.cat([
            token_ids,
            torch.full((pad_len,), pad_id, dtype=torch.long),
        ])
        mask[total_len:] = False

    chunk_ids = token_ids.view(n_chunks, chunk_size)
    chunk_mask = mask.view(n_chunks, chunk_size)

    return chunk_ids, chunk_mask


@dataclass
class ChunkedDocument:
    """
    A document that has been tokenized and split into fixed-size chunks.

    Attributes:
        chunk_ids: [N, P] — token IDs for each chunk.
        chunk_mask: [N, P] — boolean mask (True = real token, False = padding).
        metadata: Arbitrary metadata about the source document (e.g., doc ID, URL).
    """

    chunk_ids: torch.Tensor  # [N, P]
    chunk_mask: torch.Tensor  # [N, P]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chunks(self) -> int:
        """Number of chunks."""
        return self.chunk_ids.shape[0]

    @property
    def chunk_size(self) -> int:
        """Tokens per chunk (P)."""
        return self.chunk_ids.shape[1]

    @property
    def total_real_tokens(self) -> int:
        """Total number of non-padding tokens across all chunks."""
        return int(self.chunk_mask.sum().item())

    @classmethod
    def from_token_ids(
        cls,
        token_ids: list[int] | torch.Tensor,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        pad_id: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> ChunkedDocument:
        """
        Construct a ChunkedDocument from a flat token ID sequence.

        Args:
            token_ids: Flat 1-D token IDs.
            chunk_size: Tokens per chunk.
            pad_id: Padding token ID.
            metadata: Optional metadata dict.

        Returns:
            A ChunkedDocument instance.
        """
        chunk_ids, chunk_mask = chunk_token_ids(token_ids, chunk_size, pad_id)
        return cls(
            chunk_ids=chunk_ids,
            chunk_mask=chunk_mask,
            metadata=metadata or {},
        )

    def to(self, device: torch.device | str) -> ChunkedDocument:
        """Move tensors to the specified device."""
        return ChunkedDocument(
            chunk_ids=self.chunk_ids.to(device),
            chunk_mask=self.chunk_mask.to(device),
            metadata=self.metadata,
        )
