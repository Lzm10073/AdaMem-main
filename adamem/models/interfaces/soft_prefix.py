"""Soft prefix decoder interface: prepend memory tokens to query embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SoftPrefixOutput:
    logits: torch.Tensor  # [B, L, V]
    loss: torch.Tensor | None  # scalar, if labels provided
    memory_len: int  # number of memory prefix tokens


class SoftPrefixInterface(nn.Module):
    """
    Primary decoder interface.

    Prepends projected memory tokens Z to query embeddings, then runs the
    frozen LLM decoder on the concatenated sequence. The LLM sees:
        [z_1, ..., z_K, q_1, ..., q_Lq]
    and produces next-token predictions.
    """

    def forward(
        self,
        llm: nn.Module,
        memory_tokens: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SoftPrefixOutput:
        """
        Args:
            llm: Frozen LLM with .get_input_embeddings() and forward accepting inputs_embeds.
            memory_tokens: [B, K, D_llm] — projected memory tokens.
            decoder_input_ids: [B, Ld] — decoder prompt token IDs.
            decoder_attention_mask: [B, Ld] — attention mask for decoder prompt.
            labels: [B, Ld] — target token IDs for loss. -100 for positions to ignore.

        Returns:
            SoftPrefixOutput with logits and optional loss.
        """
        B, K, D = memory_tokens.shape
        Ld = decoder_input_ids.shape[1]

        # Get decoder prompt embeddings from the LLM's embedding layer
        decoder_embeds = llm.get_input_embeddings()(decoder_input_ids)  # [B, Ld, D]

        # Concatenate: [memory_tokens; decoder_prompt]
        inputs_embeds = torch.cat([memory_tokens, decoder_embeds], dim=1)  # [B, K+Ld, D]

        # Build attention mask: memory tokens are always attended to
        mem_mask = memory_tokens.new_ones(B, K, dtype=torch.long)
        if decoder_attention_mask is not None:
            full_mask = torch.cat([mem_mask, decoder_attention_mask.long()], dim=1)
        else:
            full_mask = torch.cat(
                [mem_mask, torch.ones(B, Ld, dtype=torch.long, device=memory_tokens.device)],
                dim=1,
            )

        # Build labels: mask out memory prefix positions
        full_labels = None
        if labels is not None:
            mem_labels = torch.full(
                (B, K), -100, dtype=labels.dtype, device=labels.device
            )
            full_labels = torch.cat([mem_labels, labels], dim=1)

        # Forward through LLM
        outputs = llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
        )

        return SoftPrefixOutput(
            logits=outputs.logits,
            loss=outputs.loss,
            memory_len=K,
        )
