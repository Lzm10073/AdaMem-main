"""Miscellaneous utilities for AdaMem."""

from __future__ import annotations

import os
import random

import torch
import torch.nn as nn


def seed_everything(seed: int) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Ensure deterministic algorithms where possible
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> str:
    """
    Count total and trainable parameters in a model.

    Returns:
        Formatted string like "Trainable: 12.5M / Total: 500.3M"
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Trainable: {format_number(trainable)} / Total: {format_number(total)}"


def get_device() -> torch.device:
    """
    Auto-detect the best available device.

    Priority: CUDA > MPS (Apple Silicon) > CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_number(n: int) -> str:
    """
    Format a large integer into a human-readable string.

    Examples:
        1_500_000_000 -> "1.5B"
        350_000_000 -> "350.0M"
        12_500 -> "12.5K"
        999 -> "999"
    """
    abs_n = abs(n)
    sign = "-" if n < 0 else ""

    if abs_n >= 1_000_000_000:
        return f"{sign}{abs_n / 1_000_000_000:.1f}B"
    elif abs_n >= 1_000_000:
        return f"{sign}{abs_n / 1_000_000:.1f}M"
    elif abs_n >= 1_000:
        return f"{sign}{abs_n / 1_000:.1f}K"
    else:
        return f"{sign}{abs_n}"
