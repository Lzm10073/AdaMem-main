"""Prefix-KV decoder interface: inject memory as KV pairs in early LLM layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PrefixKVOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None
    memory_len: int


class PrefixKVInterface(nn.Module):
    """
    Alternative decoder interface (if soft prefix underperforms).

    Injects memory tokens as additional key-value pairs in the first few
    LLM layers. Query tokens can attend to these injected KV pairs without
    modifying LLM weights.

    This uses HuggingFace's `past_key_values` interface, treating memory
    tokens as a pseudo-cache that the model attends to.
    """

    def __init__(self, d_llm: int, n_heads: int, head_dim: int, inject_layers: list[int]):
        super().__init__()
        self.inject_layers = inject_layers
        self.n_heads = n_heads
        self.head_dim = head_dim

        # Project memory tokens into per-layer KV pairs
        self.kv_projectors = nn.ModuleDict()
        for layer_idx in inject_layers:
            self.kv_projectors[str(layer_idx)] = nn.Linear(
                d_llm, 2 * n_heads * head_dim, bias=False
            )

    def _build_past_key_values(
        self,
        memory_tokens: torch.Tensor,
        num_llm_layers: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Build past_key_values tuple for all LLM layers."""
        B, K, D = memory_tokens.shape
        past_kvs = []

        for layer_idx in range(num_llm_layers):
            if layer_idx in self.inject_layers:
                proj = self.kv_projectors[str(layer_idx)]
                kv = proj(memory_tokens)  # [B, K, 2 * n_heads * head_dim]
                kv = kv.view(B, K, 2, self.n_heads, self.head_dim)
                k, v = kv[:, :, 0], kv[:, :, 1]  # each [B, K, n_heads, head_dim]
                k = k.transpose(1, 2)  # [B, n_heads, K, head_dim]
                v = v.transpose(1, 2)
                past_kvs.append((k.contiguous(), v.contiguous()))
            else:
                # Empty KV for non-injected layers
                empty = torch.zeros(
                    B, self.n_heads, 0, self.head_dim,
                    dtype=memory_tokens.dtype, device=memory_tokens.device,
                )
                past_kvs.append((empty, empty))

        return tuple(past_kvs)

    def forward(
        self,
        llm: nn.Module,
        memory_tokens: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> PrefixKVOutput:
        B, K, _ = memory_tokens.shape

        num_llm_layers = llm.config.num_hidden_layers
        past_key_values = self._build_past_key_values(memory_tokens, num_llm_layers)

        # Extend attention mask to include memory KV positions
        if decoder_attention_mask is not None:
            mem_mask = torch.ones(B, K, dtype=torch.long, device=memory_tokens.device)
            attention_mask = torch.cat([mem_mask, decoder_attention_mask.long()], dim=1)
        else:
            attention_mask = None

        outputs = llm(
            input_ids=decoder_input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            labels=labels,
        )

        return PrefixKVOutput(
            logits=outputs.logits,
            loss=outputs.loss,
            memory_len=K,
        )
