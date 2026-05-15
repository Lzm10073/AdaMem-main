"""Checkpoint discovery helpers for AdaMem experiment scripts."""

from __future__ import annotations

import re
from pathlib import Path


_STEP_RE = re.compile(r"(\d+)")


def checkpoint_sort_key(path: Path) -> tuple[int, str]:
    """Sort checkpoint directories by their embedded step number."""
    matches = _STEP_RE.findall(path.name)
    step = int(matches[-1]) if matches else -1
    return (step, path.name)


def resolve_checkpoint_path(path: str | Path) -> Path:
    """Resolve a user-supplied checkpoint path to a concrete file or directory."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate

    if not candidate.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {candidate}")

    if _is_checkpoint_dir(candidate):
        return candidate

    # Prefer stable aliases first, then the latest step-like directory.
    for alias in ("final", "best"):
        alias_path = candidate / alias
        if alias_path.exists():
            try:
                return resolve_checkpoint_path(alias_path)
            except FileNotFoundError:
                pass

    step_dirs = []
    for child in candidate.iterdir():
        if child.is_dir() and _is_checkpoint_dir(child):
            step_dirs.append(child)
        elif child.is_dir():
            for grandchild in child.iterdir():
                if grandchild.is_dir() and _is_checkpoint_dir(grandchild):
                    step_dirs.append(grandchild)

    if step_dirs:
        return sorted(step_dirs, key=checkpoint_sort_key)[-1]

    raise FileNotFoundError(
        f"Could not locate a checkpoint artifact under {candidate}"
    )


def _is_checkpoint_dir(path: Path) -> bool:
    return any(
        (path / filename).exists()
        for filename in ("model.pt", "training_state.pt")
    )
