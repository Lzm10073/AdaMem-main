"""AdaMem: full pipeline combining ChunkEncoder → LatentResampler → Decoder Interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from adamem.config import ModelConfig
from adamem.models.chunk_encoder import ChunkEncoder
from adamem.models.interfaces.prefix_kv import PrefixKVInterface
from adamem.models.interfaces.soft_prefix import SoftPrefixInterface
from adamem.models.projection import build_projection
from adamem.models.resampler import ResamplerOutput, build_resampler


@dataclass
class AdaMemOutput:
    """Output from the full AdaMem forward pass."""

    logits: torch.Tensor  # [B, L, V]
    loss: torch.Tensor | None
    coarse_memory: torch.Tensor  # [B, M, D]
    memory_tokens: torch.Tensor  # [B, K, D]
    cross_attn_weights: torch.Tensor | None  # [B, K, M]


class AdaMem(nn.Module):
    """
    Query-Adaptive Latent Working Memory for Long-Context Language Models.

    Three-stage pipeline:
        Stage A (offline, cacheable): ChunkEncoder encodes long context → coarse memory H
        Stage B (online): LatentResampler condenses H → K memory tokens, conditioned on query
        Stage C (frozen): Decoder LLM generates from [memory_tokens; query]
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Stage A: Chunk Encoder
        self.chunk_encoder = ChunkEncoder(
            d_model=config.d_model,
            config=config.chunk_encoder,
        )

        # Stage B: Latent Resampler (pluggable via registry)
        self.resampler = build_resampler(
            d_model=config.d_model,
            config=config.resampler,
        )

        # Projection: encoder dim → LLM dim
        self.projection = build_projection(
            d_encoder=config.d_model,
            d_llm=config.d_llm,
            config=config.projection,
        )

        # Stage C: Decoder interface (how memory tokens are fed to LLM)
        if config.decoder_interface.type == "soft_prefix":
            self.decoder_interface = SoftPrefixInterface()
        elif config.decoder_interface.type == "prefix_kv":
            self.decoder_interface = PrefixKVInterface(
                d_llm=config.d_llm,
                n_heads=8,  # Will be set from LLM config in setup_llm
                head_dim=config.d_llm // 8,
                inject_layers=config.decoder_interface.inject_layers,
            )
        else:
            raise ValueError(f"Unknown decoder interface: {config.decoder_interface.type}")

        # LLM and tokenizer are loaded separately via setup_llm()
        self.llm: nn.Module | None = None
        self.tokenizer: Any = None

    def setup_llm(
        self,
        llm_name_or_path: str | None = None,
        llm: nn.Module | None = None,
        tokenizer: Any = None,
        freeze: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """
        Load and configure the decoder LLM.

        Either provide llm_name_or_path to auto-load, or pass pre-loaded llm + tokenizer.
        """
        if llm is not None:
            self.llm = llm
            self.tokenizer = tokenizer
        else:
            name = llm_name_or_path or self.config.base_llm
            self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            self.llm = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=dtype, trust_remote_code=True
            )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if isinstance(self.decoder_interface, PrefixKVInterface) and self.llm is not None:
            n_heads = getattr(self.llm.config, "num_attention_heads", None)
            hidden_size = getattr(self.llm.config, "hidden_size", self.config.d_llm)
            if n_heads is not None and n_heads > 0:
                head_dim = hidden_size // n_heads
                # Rebuild projectors with correct LLM dimensions (the initial
                # __init__ uses placeholder n_heads/head_dim before the real
                # LLM is loaded, so the Linear layers may have wrong sizes).
                self.decoder_interface = PrefixKVInterface(
                    d_llm=hidden_size,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    inject_layers=self.config.decoder_interface.inject_layers,
                )

        if freeze:
            self.freeze_llm()

    def freeze_llm(self) -> None:
        """Freeze all LLM parameters."""
        if self.llm is not None:
            for param in self.llm.parameters():
                param.requires_grad = False

    def unfreeze_llm_top_layers(self, n_layers: int) -> None:
        """Unfreeze top N layers of the LLM (for Phase 3)."""
        if self.llm is None:
            return
        # HuggingFace models typically have .model.layers
        layers = None
        if hasattr(self.llm, "model") and hasattr(self.llm.model, "layers"):
            layers = self.llm.model.layers
        elif hasattr(self.llm, "transformer") and hasattr(self.llm.transformer, "h"):
            layers = self.llm.transformer.h

        if layers is not None:
            for layer in layers[-n_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

    def get_llm_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get token embeddings from the frozen LLM embedding layer."""
        return self.llm.get_input_embeddings()(input_ids)

    # -----------------------------------------------------------------------
    # Stage A: Encode context → coarse memory (cacheable)
    # -----------------------------------------------------------------------
    def encode_context(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Stage A: Encode long context into coarse memory.

        Args:
            context_ids: [B, L] flat or [B, N, P] pre-chunked token IDs.
            context_mask: same shape as context_ids — attention mask.

        Returns:
            coarse_memory: [B, M, D] — cacheable coarse memory.
        """
        # Handle pre-chunked input [B, N, P] from data pipeline
        if context_ids.dim() == 3:
            B, N, P = context_ids.shape
            context_ids = context_ids.reshape(B, N * P)
            if context_mask is not None:
                context_mask = context_mask.reshape(B, N * P)

        with torch.no_grad():
            context_embeds = self.get_llm_embeddings(context_ids)  # [B, L, D_llm]

        # Cast to chunk encoder dtype (LLM may be bfloat16, encoder is float32)
        context_embeds = context_embeds.to(self.chunk_encoder.out_norm.weight.dtype)
        return self.chunk_encoder.encode_long_context(context_embeds, context_mask)

    # -----------------------------------------------------------------------
    # Stage B: Resample coarse memory → K memory tokens (query-conditioned)
    # -----------------------------------------------------------------------
    def resample(
        self,
        coarse_memory: torch.Tensor,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> ResamplerOutput:
        """
        Stage B: Query-conditioned resampling.

        Args:
            coarse_memory: [B, M, D] — from encode_context().
            query_ids: [B, Lq] — query token IDs.
            query_mask: [B, Lq] — query attention mask.

        Returns:
            ResamplerOutput with memory_tokens [B, K, D] and cross_attn_weights.
        """
        with torch.no_grad():
            query_embeds = self.get_llm_embeddings(query_ids)
        query_embeds = query_embeds.to(coarse_memory.dtype)
        return self.resampler(coarse_memory, query_embeds)

    # -----------------------------------------------------------------------
    # Full forward (training)
    # -----------------------------------------------------------------------
    def forward(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        query_ids: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        coarse_memory: torch.Tensor | None = None,
    ) -> AdaMemOutput:
        """
        Full AdaMem forward pass (Stages A → B → C).

        For training efficiency, coarse_memory can be pre-computed and passed
        directly (skipping Stage A).

        Args:
            context_ids: [B, L] — long context token IDs.
            context_mask: [B, L] — context attention mask.
            query_ids: [B, Lq] — query token IDs.
            query_mask: [B, Lq] — query attention mask.
            decoder_input_ids: [B, Ld] — decoder prompt token IDs.
            decoder_attention_mask: [B, Ld] — decoder prompt attention mask.
            labels: [B, Ld] — target token IDs (-100 to ignore).
            coarse_memory: [B, M, D] — pre-computed coarse memory (optional).
        """
        if query_ids is None:
            raise ValueError("query_ids must be provided")

        # Stage A: Encode context (or use cached)
        if coarse_memory is None:
            coarse_memory = self.encode_context(context_ids, context_mask)

        # Stage B: Resample
        with torch.no_grad():
            query_embeds = self.get_llm_embeddings(query_ids)
        # Cast to resampler dtype (LLM embeds may be bfloat16)
        query_embeds = query_embeds.to(coarse_memory.dtype)
        resampler_out = self.resampler(coarse_memory, query_embeds)

        # Project to LLM dim, then cast to LLM dtype for decoder
        memory_tokens = self.projection(resampler_out.memory_tokens)  # [B, K, D_llm]
        memory_tokens = memory_tokens.to(self.llm.get_input_embeddings().weight.dtype)

        decoder_input_ids = decoder_input_ids if decoder_input_ids is not None else query_ids
        decoder_attention_mask = (
            decoder_attention_mask if decoder_attention_mask is not None else query_mask
        )

        # Stage C: Decoder
        dec_out = self.decoder_interface(
            llm=self.llm,
            memory_tokens=memory_tokens,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
        )

        return AdaMemOutput(
            logits=dec_out.logits,
            loss=dec_out.loss,
            coarse_memory=coarse_memory,
            memory_tokens=resampler_out.memory_tokens,
            cross_attn_weights=resampler_out.cross_attn_weights,
        )

    @torch.no_grad()
    def generate(
        self,
        context_ids: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        query_ids: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        coarse_memory: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        **generate_kwargs,
    ) -> torch.Tensor:
        """
        Generate with AdaMem memory prefix.

        Returns generated token IDs.
        """
        if query_ids is None:
            raise ValueError("query_ids must be provided")

        if coarse_memory is None:
            coarse_memory = self.encode_context(context_ids, context_mask)

        query_embeds = self.get_llm_embeddings(query_ids)
        query_embeds = query_embeds.to(coarse_memory.dtype)
        resampler_out = self.resampler(coarse_memory, query_embeds)
        memory_tokens = self.projection(resampler_out.memory_tokens)
        memory_tokens = memory_tokens.to(self.llm.get_input_embeddings().weight.dtype)

        decoder_input_ids = decoder_input_ids if decoder_input_ids is not None else query_ids
        decoder_attention_mask = (
            decoder_attention_mask if decoder_attention_mask is not None else query_mask
        )

        if isinstance(self.decoder_interface, PrefixKVInterface):
            num_llm_layers = self.llm.config.num_hidden_layers
            past_key_values = self.decoder_interface._build_past_key_values(
                memory_tokens, num_llm_layers
            )
            if decoder_attention_mask is not None:
                mem_mask = torch.ones(
                    decoder_input_ids.shape[0],
                    memory_tokens.shape[1],
                    dtype=torch.long,
                    device=decoder_input_ids.device,
                )
                attention_mask = torch.cat([mem_mask, decoder_attention_mask.long()], dim=1)
            else:
                attention_mask = None
            return self.llm.generate(
                input_ids=decoder_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                **generate_kwargs,
            )

        # Build prefix embeddings
        decoder_embeds = self.get_llm_embeddings(decoder_input_ids)
        prefix_embeds = torch.cat([memory_tokens, decoder_embeds], dim=1)  # [B, K+Ld, D]
        B, L, _ = prefix_embeds.shape

        # Attention mask
        mem_mask = torch.ones(
            B,
            memory_tokens.shape[1],
            dtype=torch.long,
            device=prefix_embeds.device,
        )
        if decoder_attention_mask is not None:
            attn_mask = torch.cat([mem_mask, decoder_attention_mask.long()], dim=1)
        else:
            attn_mask = torch.ones(B, L, dtype=torch.long, device=prefix_embeds.device)

        return self.llm.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            **generate_kwargs,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only trainable parameters (encoder + resampler + projection)."""
        params = []
        for module in [self.chunk_encoder, self.resampler, self.projection, self.decoder_interface]:
            params.extend(p for p in module.parameters() if p.requires_grad)
        return params

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
