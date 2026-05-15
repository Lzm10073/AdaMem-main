"""Stage B: Latent Resampler — query-conditioned cross-attention over coarse memory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from adamem.config import ResamplerConfig

# ---------------------------------------------------------------------------
# Registry for resampler variants (extensible for DiffMem, etc.)
# ---------------------------------------------------------------------------
_RESAMPLER_REGISTRY: dict[str, type[BaseResampler]] = {}


def register_resampler(name: str):
    """Decorator to register a resampler class."""

    def wrapper(cls):
        _RESAMPLER_REGISTRY[name] = cls
        return cls

    return wrapper


def build_resampler(d_model: int, config: ResamplerConfig) -> BaseResampler:
    """Construct a resampler by config type name."""
    cls = _RESAMPLER_REGISTRY.get(config.type)
    if cls is None:
        raise ValueError(
            f"Unknown resampler type '{config.type}'. "
            f"Available: {list(_RESAMPLER_REGISTRY.keys())}"
        )
    return cls(d_model=d_model, config=config)


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------
class ResamplerOutput(NamedTuple):
    memory_tokens: torch.Tensor  # [B, K, D]
    cross_attn_weights: torch.Tensor | None  # [B, K, M] (last layer)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class BaseResampler(ABC, nn.Module):
    """Abstract base for resamplers. DiffMem will subclass this."""

    @abstractmethod
    def forward(
        self,
        coarse_memory: torch.Tensor,
        query_emb: torch.Tensor,
    ) -> ResamplerOutput:
        """
        Args:
            coarse_memory: [B, M, D] from ChunkEncoder.
            query_emb: [B, Lq, D] query token embeddings.

        Returns:
            ResamplerOutput with memory_tokens [B, K, D] and optional attention weights.
        """
        ...


# ---------------------------------------------------------------------------
# FiLM-conditioned Latent Resampler (primary variant)
# ---------------------------------------------------------------------------
@register_resampler("film")
class LatentResampler(BaseResampler):
    """
    Query-conditioned cross-attention resampler with FiLM modulation.

    K learnable latent queries cross-attend to coarse memory H,
    conditioned on the input query via FiLM (Feature-wise Linear Modulation).
    Produces K fixed-budget memory tokens for the decoder LLM.
    """

    def __init__(self, d_model: int, config: ResamplerConfig | None = None):
        super().__init__()
        config = config or ResamplerConfig()
        self.K = config.n_latents
        self.d_model = d_model

        self.latent_queries = nn.Parameter(
            torch.randn(config.n_latents, d_model) * 0.02
        )

        # Attention pooling for query: learns which query tokens matter most
        # for FiLM conditioning, instead of a simple mean that loses
        # per-token information (important for multi-hop questions).
        self.query_pool = nn.Linear(d_model, 1)

        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        # FiLM: query → (gamma, beta) for latent modulation
                        "film": nn.Sequential(
                            nn.Linear(d_model, d_model * 2),
                            nn.GELU(),
                        ),
                        # Self-attention among latent slots
                        "self_attn": nn.MultiheadAttention(
                            d_model,
                            config.n_heads,
                            dropout=config.dropout,
                            batch_first=True,
                        ),
                        # Cross-attention: latents attend to coarse memory
                        "cross_attn": nn.MultiheadAttention(
                            d_model,
                            config.n_heads,
                            dropout=config.dropout,
                            batch_first=True,
                        ),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 4),
                            nn.GELU(),
                            nn.Linear(d_model * 4, d_model),
                        ),
                        "norm1": nn.LayerNorm(d_model),
                        "norm2": nn.LayerNorm(d_model),
                        "norm3": nn.LayerNorm(d_model),
                    }
                )
            )

        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        coarse_memory: torch.Tensor,
        query_emb: torch.Tensor,
    ) -> ResamplerOutput:
        B = coarse_memory.shape[0]
        z = self.latent_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, D]

        # Attention-pooled query representation (instead of mean pooling)
        pool_scores = self.query_pool(query_emb).squeeze(-1)  # [B, Lq]
        pool_weights = F.softmax(pool_scores, dim=-1)  # [B, Lq]
        q_pool = torch.einsum("bl,bld->bd", pool_weights, query_emb)  # [B, D]

        attn_weights = None
        for layer in self.layers:
            # FiLM conditioning from query
            film_out = layer["film"](q_pool)  # [B, 2D]
            gamma, beta = film_out.chunk(2, dim=-1)  # each [B, D]
            z = z * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

            # Self-attention among latent slots
            z_normed = layer["norm1"](z)
            z = z + layer["self_attn"](z_normed, z_normed, z_normed, need_weights=False)[0]

            # Cross-attention to coarse memory
            z_normed = layer["norm2"](z)
            cross_out, attn_weights = layer["cross_attn"](
                z_normed, coarse_memory, coarse_memory, need_weights=True
            )
            z = z + cross_out

            # FFN
            z_normed = layer["norm3"](z)
            z = z + layer["ffn"](z_normed)

        z = self.out_norm(z)
        return ResamplerOutput(memory_tokens=z, cross_attn_weights=attn_weights)


# ---------------------------------------------------------------------------
# Minimal cross-attention-only variant (no FiLM, for ablation)
# ---------------------------------------------------------------------------
@register_resampler("cross_attn_only")
class CrossAttentionResampler(BaseResampler):
    """Query-agnostic resampler (ablation baseline). No FiLM conditioning."""

    def __init__(self, d_model: int, config: ResamplerConfig | None = None):
        super().__init__()
        config = config or ResamplerConfig()
        self.K = config.n_latents

        self.latent_queries = nn.Parameter(
            torch.randn(config.n_latents, d_model) * 0.02
        )

        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "self_attn": nn.MultiheadAttention(
                            d_model, config.n_heads, dropout=config.dropout, batch_first=True
                        ),
                        "cross_attn": nn.MultiheadAttention(
                            d_model, config.n_heads, dropout=config.dropout, batch_first=True
                        ),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 4),
                            nn.GELU(),
                            nn.Linear(d_model * 4, d_model),
                        ),
                        "norm1": nn.LayerNorm(d_model),
                        "norm2": nn.LayerNorm(d_model),
                        "norm3": nn.LayerNorm(d_model),
                    }
                )
            )

        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        coarse_memory: torch.Tensor,
        query_emb: torch.Tensor,
    ) -> ResamplerOutput:
        B = coarse_memory.shape[0]
        z = self.latent_queries.unsqueeze(0).expand(B, -1, -1)

        attn_weights = None
        for layer in self.layers:
            z_normed = layer["norm1"](z)
            z = z + layer["self_attn"](z_normed, z_normed, z_normed, need_weights=False)[0]

            z_normed = layer["norm2"](z)
            cross_out, attn_weights = layer["cross_attn"](
                z_normed, coarse_memory, coarse_memory, need_weights=True
            )
            z = z + cross_out

            z_normed = layer["norm3"](z)
            z = z + layer["ffn"](z_normed)

        z = self.out_norm(z)
        return ResamplerOutput(memory_tokens=z, cross_attn_weights=attn_weights)
