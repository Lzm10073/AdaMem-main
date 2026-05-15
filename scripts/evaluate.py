#!/usr/bin/env python3
"""Compatibility wrapper for the canonical experiment evaluation script."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AdaMem evaluation wrapper. Delegates to experiments/step3_evaluate.py."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory.")
    parser.add_argument("--benchmark", type=str, required=True, help="Benchmark alias.")
    parser.add_argument("--split", type=str, default=None, help="Legacy argument; ignored.")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Legacy argument; ignored.")
    parser.add_argument("--device", type=str, default=None, help="Legacy argument; ignored.")
    parser.add_argument("--config", type=str, default=None, help="Optional config YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "experiments" / "step3_evaluate.py"),
        "--checkpoint",
        args.checkpoint,
        "--benchmarks",
        args.benchmark,
        "--output_dir",
        args.output_dir,
    ]
    if args.max_samples is not None:
        cmd.extend(["--max_samples", str(args.max_samples)])
    if args.config is not None:
        cmd.extend(["--config", args.config])

    raise SystemExit(subprocess.run(cmd, cwd=str(PROJECT_ROOT)).returncode)


if __name__ == "__main__":
    main()
