"""Stage A: Chunk Encoder — encodes each chunk into S summary states (cacheable)."""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from adamem.config import ChunkEncoderConfig


class ChunkEncoder(nn.Module):
    """
    Encode each text chunk independently into S learnable summary states.

    Given N chunks of P tokens each, produces M = N * S coarse memory vectors.
    This output is query-independent and cacheable across queries.

    Architecture: learnable summary tokens are prepended to each chunk, then
    processed through a shallow Transformer encoder. Only the summary positions
    are retained as output.
    """

    def __init__(self, d_model: int, config: ChunkEncoderConfig | None = None):
        super().__init__()
        config = config or ChunkEncoderConfig()
        self.d_model = d_model
        self.S = config.summary_per_chunk
        self.P = config.chunk_size

        # Learnable summary tokens prepended to each chunk
        self.summary_tokens = nn.Parameter(
            torch.randn(self.S, d_model) * 0.02
        )

        # Positional embeddings for the S+P positions within each chunk.
        # Without these, the TransformerEncoder has no positional information
        # and cannot distinguish summary vs content token positions.
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1, self.S + self.P, d_model) * 0.02
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=config.n_heads,
            dim_feedforward=d_model * 4,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for stable training
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        chunk_embeds: torch.Tensor,
        chunk_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encode chunked embeddings into coarse memory.

        Args:
            chunk_embeds: [B, N, P, D] — N chunks of P token embeddings each.
            chunk_mask: [B, N, P] — True for valid tokens, False for padding.

        Returns:
            coarse_memory: [B, M, D] where M = N * S.
        """
        B, N, P, D = chunk_embeds.shape
        S = self.S

        # Prepend S learnable summary tokens to each chunk
        summ = self.summary_tokens.unsqueeze(0).unsqueeze(0).expand(B, N, S, D)
        x = torch.cat([summ, chunk_embeds], dim=2)  # [B, N, S+P, D]

        # Add positional embeddings (broadcasts over B and N)
        seq_len = x.shape[2]  # S+P (may be < self.S+self.P if P was truncated)
        x = x + self.pos_embed[:, :, :seq_len, :]

        # Build attention mask: summary tokens are always valid
        if chunk_mask is not None:
            summ_mask = chunk_mask.new_ones(B, N, S)
            full_mask = torch.cat([summ_mask, chunk_mask], dim=2)  # [B, N, S+P]
            # nn.TransformerEncoder expects src_key_padding_mask where True = ignore
            pad_mask = ~full_mask
            pad_mask = rearrange(pad_mask, "b n l -> (b n) l")
        else:
            pad_mask = None

        x = rearrange(x, "b n l d -> (b n) l d")
        x = self.encoder(x, src_key_padding_mask=pad_mask)

        # Extract only summary positions
        x = x[:, :S, :]  # [(B*N), S, D]
        x = self.out_norm(x)
        return rearrange(x, "(b n) s d -> b (n s) d", b=B, n=N)

    def encode_long_context(
        self,
        token_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Convenience: chunk a flat sequence then encode.

        Args:
            token_embeds: [B, L, D] — full context embeddings.
            attention_mask: [B, L] — True for valid tokens.

        Returns:
            coarse_memory: [B, M, D]
        """
        B, L, D = token_embeds.shape
        P = self.P

        # Pad to multiple of P
        pad_len = (P - L % P) % P
        if pad_len > 0:
            token_embeds = nn.functional.pad(token_embeds, (0, 0, 0, pad_len))
            if attention_mask is not None:
                attention_mask = nn.functional.pad(attention_mask, (0, pad_len), value=False)

        N = (L + pad_len) // P
        chunks = rearrange(token_embeds, "b (n p) d -> b n p d", p=P)
        mask = None
        if attention_mask is not None:
            mask = rearrange(attention_mask, "b (n p) -> b n p", p=P)

        return self.forward(chunks, mask)
