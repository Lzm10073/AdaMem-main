"""Projection layers: map encoder dim → LLM dim."""

from __future__ import annotations

import torch.nn as nn

from adamem.config import ProjectionConfig


def build_projection(d_encoder: int, d_llm: int, config: ProjectionConfig | None = None) -> nn.Module:
    """Factory for projection layers."""
    config = config or ProjectionConfig()
    if config.type == "linear":
        return LinearProjection(d_encoder, d_llm)
    elif config.type == "mlp":
        return MLPProjection(d_encoder, d_llm)
    raise ValueError(f"Unknown projection type: {config.type}")


class LinearProjection(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        return self.norm(self.proj(x))


class MLPProjection(nn.Module):
    """Two-layer MLP projection (following LLaVA)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
            nn.LayerNorm(d_out),
        )

    def forward(self, x):
        return self.net(x)
