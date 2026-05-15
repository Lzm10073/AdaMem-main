#!/usr/bin/env python3
"""Compatibility wrapper for the canonical experiment training scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AdaMem training wrapper. Delegates to experiments/step1_pretrain.py "
        "or experiments/step2_finetune.py."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--resume", type=str, default=None, help="Resume checkpoint path.")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output dir.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--pilot", action="store_true", help="Pilot mode for Phase 1.")
    parser.add_argument("--device", type=str, default=None, help="Override device for Phase 1.")
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B for Phase 1.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.phase == 1:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "step1_pretrain.py"),
            "--config",
            args.config,
        ]
        if args.resume:
            cmd.extend(["--resume", args.resume])
        if args.output_dir:
            cmd.extend(["--output_dir", args.output_dir])
        if args.seed is not None:
            cmd.extend(["--seed", str(args.seed)])
        if args.device:
            cmd.extend(["--device", args.device])
        if args.pilot:
            cmd.append("--pilot")
        if args.no_wandb:
            cmd.append("--no_wandb")
    elif args.phase == 2:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "step2_finetune.py"),
            "--config",
            args.config,
        ]
        if args.resume:
            cmd.extend(["--checkpoint", args.resume])
        if args.output_dir:
            cmd.extend(["--output_dir", args.output_dir])
        if args.seed is not None:
            cmd.extend(["--seed", str(args.seed)])
    else:
        raise SystemExit(
            "Phase 3 does not have a dedicated canonical script yet. "
            "Use experiments/step2_finetune.py as the base if you want to add "
            "decoder unfreezing."
        )

    raise SystemExit(subprocess.run(cmd, cwd=str(PROJECT_ROOT)).returncode)


if __name__ == "__main__":
    main()
