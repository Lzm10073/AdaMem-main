#!/usr/bin/env python3
"""AdaMem Ablation Study Manager.

Generates configs, runs ablation experiments, and collects/compares results.

Usage:
    python experiments/step4_ablation.py --generate_configs  # Generate all ablation configs
    python experiments/step4_ablation.py --run K_16          # Run a specific ablation
    python experiments/step4_ablation.py --run all           # Run all ablations
    python experiments/step4_ablation.py --collect           # Collect and compare results
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.config import AdaMemConfig
from adamem.utils.checkpoints import resolve_checkpoint_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("adamem.ablation")

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
ABLATION_CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs" / "ablations"
RESULTS_DIR = PROJECT_ROOT / "results" / "ablations"
LOGS_DIR = PROJECT_ROOT / "logs" / "ablations"

# Scripts invoked for each ablation run
PHASE1_SCRIPT = PROJECT_ROOT / "experiments" / "step1_pretrain.py"
PHASE2_SCRIPT = PROJECT_ROOT / "experiments" / "step2_finetune.py"
EVAL_SCRIPT = PROJECT_ROOT / "experiments" / "step3_evaluate.py"


# ---------------------------------------------------------------------------
# Ablation matrix definition
# ---------------------------------------------------------------------------
@dataclass
class AblationSpec:
    """Specification for a single ablation experiment."""

    name: str
    # Dot-separated path into the config dict (e.g. "model.resampler.n_latents")
    param_path: str
    value: Any
    default_value: Any


ABLATION_MATRIX: list[AblationSpec] = [
    # Latent count (K)
    AblationSpec("K_16", "model.resampler.n_latents", 16, 32),
    AblationSpec("K_64", "model.resampler.n_latents", 64, 32),
    AblationSpec("K_128", "model.resampler.n_latents", 128, 32),
    # Summary states per chunk (S)
    AblationSpec("S_1", "model.chunk_encoder.summary_per_chunk", 1, 2),
    AblationSpec("S_4", "model.chunk_encoder.summary_per_chunk", 4, 2),
    # Chunk size (P)
    AblationSpec("P_128", "model.chunk_encoder.chunk_size", 128, 256),
    AblationSpec("P_512", "model.chunk_encoder.chunk_size", 512, 256),
    # Resampler type
    AblationSpec("no_film", "model.resampler.type", "cross_attn_only", "film"),
    # Distillation weight
    AblationSpec("no_distill", "training.phase1.alpha", 0.0, 0.5),
    AblationSpec("high_distill", "training.phase1.alpha", 1.0, 0.5),
    # Contrastive loss weight
    AblationSpec("no_contrastive", "training.phase2.beta", 0.0, 0.1),
    # Diversity loss weight
    AblationSpec("no_diversity", "training.phase2.gamma", 0.0, 0.01),
    # Projection type
    AblationSpec("linear_proj", "model.projection.type", "linear", "mlp"),
    # Encoder depth
    AblationSpec("encoder_2L", "model.chunk_encoder.n_layers", 2, 4),
    AblationSpec("encoder_6L", "model.chunk_encoder.n_layers", 6, 4),
    # Resampler depth
    AblationSpec("resampler_4L", "model.resampler.n_layers", 4, 2),
]

# Benchmarks to evaluate each ablation against
EVAL_BENCHMARKS = ["longbench_multidoc", "hotpotqa"]


# ---------------------------------------------------------------------------
# Config manipulation helpers
# ---------------------------------------------------------------------------
def _config_to_nested_dict(config: AdaMemConfig) -> dict:
    """Convert an AdaMemConfig to a nested dict via dataclasses.asdict."""
    import dataclasses

    return dataclasses.asdict(config)


def _set_nested(d: dict, dotpath: str, value: Any) -> None:
    """Set a value in a nested dict using a dot-separated path.

    Example:
        _set_nested(d, "model.resampler.n_latents", 64)
    """
    keys = dotpath.split(".")
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value


def _get_nested(d: dict, dotpath: str) -> Any:
    """Get a value from a nested dict using a dot-separated path."""
    keys = dotpath.split(".")
    for key in keys:
        d = d[key]
    return d


def generate_ablation_config(
    base_config: AdaMemConfig,
    spec: AblationSpec,
    output_path: Path,
) -> None:
    """Generate a single ablation config YAML from the base config."""
    d = _config_to_nested_dict(base_config)

    # Set the ablation parameter
    _set_nested(d, spec.param_path, spec.value)

    # Shorten training for ablation efficiency
    _set_nested(d, "training.phase1.max_steps", 5000)
    _set_nested(d, "training.phase2.max_steps", 2000)

    # Use HotpotQA + NarrativeQA for Phase 2 (avoid LongBench data leakage)
    _set_nested(d, "data.task_datasets", ["hotpot_qa", "narrativeqa"])

    # Set output dir for this ablation
    _set_nested(d, "training.output_dir", f"outputs/ablations/{spec.name}")

    # Reconstruct and save
    cfg = AdaMemConfig.from_dict(d)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(output_path)
    logger.info("Generated config: %s  (%s = %s)", output_path, spec.param_path, spec.value)


# ---------------------------------------------------------------------------
# Generate all configs
# ---------------------------------------------------------------------------
def cmd_generate_configs() -> None:
    """Generate YAML config files for every ablation in the matrix."""
    logger.info("Generating ablation configs from base: %s", DEFAULT_CONFIG)

    if DEFAULT_CONFIG.exists():
        base_config = AdaMemConfig.from_yaml(DEFAULT_CONFIG)
    else:
        logger.warning("Default config not found at %s, using built-in defaults.", DEFAULT_CONFIG)
        base_config = AdaMemConfig()

    ABLATION_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    # Also generate a "default" baseline config with shortened training
    d = _config_to_nested_dict(base_config)
    _set_nested(d, "training.phase1.max_steps", 5000)
    _set_nested(d, "training.phase2.max_steps", 2000)
    _set_nested(d, "data.task_datasets", ["hotpot_qa", "narrativeqa"])
    _set_nested(d, "training.output_dir", "outputs/ablations/default")
    baseline_cfg = AdaMemConfig.from_dict(d)
    baseline_path = ABLATION_CONFIG_DIR / "default.yaml"
    baseline_cfg.to_yaml(baseline_path)
    logger.info("Generated baseline config: %s", baseline_path)

    for spec in ABLATION_MATRIX:
        output_path = ABLATION_CONFIG_DIR / f"{spec.name}.yaml"
        generate_ablation_config(base_config, spec, output_path)

    logger.info(
        "Generated %d ablation configs + 1 baseline in %s",
        len(ABLATION_MATRIX),
        ABLATION_CONFIG_DIR,
    )


# ---------------------------------------------------------------------------
# Run a single ablation
# ---------------------------------------------------------------------------
def run_single_ablation(name: str) -> bool:
    """Run Phase 1 + Phase 2 + evaluation for one ablation.

    Returns True if all steps succeeded.
    """
    config_path = ABLATION_CONFIG_DIR / f"{name}.yaml"
    if not config_path.exists():
        logger.error("Config not found: %s. Run --generate_configs first.", config_path)
        return False

    output_dir = Path(f"outputs/ablations/{name}")
    result_dir = RESULTS_DIR / name
    log_dir = LOGS_DIR / name
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    overall_ok = True

    # --- Phase 1: Pretraining ---
    phase1_root = output_dir / "phase1"
    phase1_final = phase1_root / "final"
    if phase1_final.exists():
        logger.info("[%s] Phase 1 checkpoint exists, skipping.", name)
    else:
        logger.info("[%s] Starting Phase 1 pretraining...", name)
        t0 = time.time()
        ok = _run_subprocess(
            [
                sys.executable, str(PHASE1_SCRIPT),
                "--config", str(config_path),
                "--output_dir", str(phase1_root),
            ],
            log_path=log_dir / "phase1.log",
            label=f"{name}/phase1",
        )
        elapsed = time.time() - t0
        logger.info("[%s] Phase 1 finished in %.1fs (success=%s)", name, elapsed, ok)
        if not ok:
            overall_ok = False

    # Find the latest Phase 1 checkpoint
    try:
        phase1_ckpt = resolve_checkpoint_path(phase1_root)
    except FileNotFoundError:
        logger.error("[%s] No Phase 1 checkpoint found, cannot proceed.", name)
        return False

    # --- Phase 2: Fine-tuning ---
    phase2_ckpt_dir = output_dir / "phase2"
    try:
        phase2_ckpt = resolve_checkpoint_path(phase2_ckpt_dir)
        logger.info("[%s] Phase 2 checkpoint exists, skipping.", name)
    except FileNotFoundError:
        phase2_ckpt = None
        logger.info("[%s] Starting Phase 2 fine-tuning (resume from %s)...", name, phase1_ckpt)
        t0 = time.time()
        ok = _run_subprocess(
            [
                sys.executable, str(PHASE2_SCRIPT),
                "--config", str(config_path),
                "--checkpoint", str(phase1_ckpt),
                "--output_dir", str(phase2_ckpt_dir),
            ],
            log_path=log_dir / "phase2.log",
            label=f"{name}/phase2",
        )
        elapsed = time.time() - t0
        logger.info("[%s] Phase 2 finished in %.1fs (success=%s)", name, elapsed, ok)
        if not ok:
            overall_ok = False

    # Find the latest Phase 2 checkpoint
    try:
        phase2_ckpt = resolve_checkpoint_path(phase2_ckpt_dir)
    except FileNotFoundError:
        # Fallback: use the Phase 1 checkpoint for evaluation
        logger.warning("[%s] No Phase 2 checkpoint, evaluating from Phase 1.", name)
        phase2_ckpt = phase1_ckpt

    # --- Evaluation on each benchmark ---
    for bench in EVAL_BENCHMARKS:
        result_file = result_dir / f"{bench}_test_results.json"
        if result_file.exists():
            logger.info("[%s] Eval results for %s exist, skipping.", name, bench)
            continue

        logger.info("[%s] Evaluating on %s...", name, bench)
        t0 = time.time()
        ok = _run_subprocess(
            [
                sys.executable, str(EVAL_SCRIPT),
                "--checkpoint", str(phase2_ckpt),
                "--benchmarks", bench,
                "--output_dir", str(result_dir),
            ],
            log_path=log_dir / f"eval_{bench}.log",
            label=f"{name}/eval_{bench}",
        )
        elapsed = time.time() - t0
        logger.info("[%s] Eval %s finished in %.1fs (success=%s)", name, bench, elapsed, ok)
        if not ok:
            overall_ok = False

    return overall_ok

def _run_subprocess(
    cmd: list[str],
    log_path: Path,
    label: str,
) -> bool:
    """Run a command as a subprocess, capturing output to a log file.

    Returns True if the process exits with code 0.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[%s] Command: %s", label, " ".join(cmd))
    logger.info("[%s] Log file: %s", label, log_path)

    try:
        with open(log_path, "w") as log_f:
            result = subprocess.run(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=str(PROJECT_ROOT),
            )
        if result.returncode != 0:
            logger.error("[%s] Exited with code %d. See %s", label, result.returncode, log_path)
            return False
        return True
    except Exception as e:
        logger.error("[%s] Failed to run: %s", label, e)
        return False


# ---------------------------------------------------------------------------
# Run ablations
# ---------------------------------------------------------------------------
def cmd_run(name: str) -> None:
    """Run one or all ablation experiments."""
    if name == "all":
        # Run default baseline first, then all ablations
        names = ["default"] + [spec.name for spec in ABLATION_MATRIX]
    else:
        names = [name]

    total = len(names)
    succeeded = 0
    failed_names: list[str] = []

    for i, n in enumerate(names, 1):
        logger.info("=" * 60)
        logger.info("Running ablation %d/%d: %s", i, total, n)
        logger.info("=" * 60)
        t0 = time.time()
        ok = run_single_ablation(n)
        elapsed = time.time() - t0
        if ok:
            succeeded += 1
            logger.info("Ablation %s completed successfully in %.1fs", n, elapsed)
        else:
            failed_names.append(n)
            logger.warning("Ablation %s had failures (%.1fs). Continuing...", n, elapsed)

    logger.info("=" * 60)
    logger.info("Ablation run complete: %d/%d succeeded.", succeeded, total)
    if failed_names:
        logger.warning("Failed: %s", ", ".join(failed_names))


# ---------------------------------------------------------------------------
# Collect and compare results
# ---------------------------------------------------------------------------
def cmd_collect() -> None:
    """Collect results from all ablation experiments and generate comparison tables."""
    if not RESULTS_DIR.exists():
        logger.error("Results directory not found: %s", RESULTS_DIR)
        logger.error("Run ablations first with --run all")
        return

    # Collect results for each ablation
    all_results: dict[str, dict[str, Any]] = {}
    ablation_dirs = sorted(RESULTS_DIR.iterdir())

    for ablation_dir in ablation_dirs:
        if not ablation_dir.is_dir():
            continue
        ablation_name = ablation_dir.name
        ablation_results: dict[str, Any] = {"name": ablation_name}

        for bench in EVAL_BENCHMARKS:
            result_file = ablation_dir / f"{bench}_test_results.json"
            if not result_file.exists():
                result_file = ablation_dir / f"{bench}.json"
            if result_file.exists():
                with open(result_file) as f:
                    data = json.load(f)
                metrics = data.get("metrics", {})
                for metric_name, metric_val in metrics.items():
                    col_name = f"{bench}_{metric_name}"
                    ablation_results[col_name] = metric_val
            else:
                logger.warning("Missing results: %s/%s", ablation_name, bench)

        all_results[ablation_name] = ablation_results

    if not all_results:
        logger.error("No results found in %s", RESULTS_DIR)
        return

    # Build a table with all metrics
    # Determine columns: name + all metric columns found
    all_metric_cols: list[str] = []
    for res in all_results.values():
        for k in res:
            if k != "name" and k not in all_metric_cols:
                all_metric_cols.append(k)

    # Sort columns for consistent ordering
    all_metric_cols.sort()

    # Find the "default" row for computing deltas
    default_row = all_results.get("default", {})

    # Compute a primary sort metric: average F1 across benchmarks
    def _avg_f1(row: dict) -> float:
        f1_vals = [v for k, v in row.items() if k.endswith("_f1") and isinstance(v, (int, float))]
        return sum(f1_vals) / max(len(f1_vals), 1)

    # Sort rows by average F1 (descending)
    sorted_names = sorted(all_results.keys(), key=lambda n: _avg_f1(all_results[n]), reverse=True)

    # --- Write CSV ---
    csv_path = RESULTS_DIR / "ablation_comparison.csv"
    _write_csv(csv_path, sorted_names, all_results, all_metric_cols, default_row)
    logger.info("CSV saved to %s", csv_path)

    # --- Print Markdown table ---
    _print_markdown_table(sorted_names, all_results, all_metric_cols, default_row)

    # --- Print summary of key findings ---
    _print_summary(sorted_names, all_results)


def _write_csv(
    path: Path,
    sorted_names: list[str],
    all_results: dict[str, dict],
    metric_cols: list[str],
    default_row: dict,
) -> None:
    """Write ablation comparison as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    headers = ["name"] + metric_cols + [f"{c}_delta" for c in metric_cols]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for name in sorted_names:
            row = all_results[name]
            values = [name]
            deltas = []
            for col in metric_cols:
                val = row.get(col, "")
                values.append(_fmt_val(val))
                # Compute delta from default
                default_val = default_row.get(col)
                if isinstance(val, (int, float)) and isinstance(default_val, (int, float)):
                    delta = val - default_val
                    deltas.append(f"{delta:+.4f}")
                else:
                    deltas.append("")
            values.extend(deltas)
            writer.writerow(values)


def _print_markdown_table(
    sorted_names: list[str],
    all_results: dict[str, dict],
    metric_cols: list[str],
    default_row: dict,
) -> None:
    """Print a Markdown-formatted comparison table to stdout."""
    # Select key columns for readability: F1 columns + EM columns
    key_cols = [c for c in metric_cols if c.endswith("_f1") or c.endswith("_em")]
    if not key_cols:
        key_cols = metric_cols[:6]  # fallback: first 6 columns

    # Find best value for each column
    best_vals: dict[str, float] = {}
    for col in key_cols:
        vals = []
        for name in sorted_names:
            v = all_results[name].get(col)
            if isinstance(v, (int, float)):
                vals.append(v)
        if vals:
            best_vals[col] = max(vals)

    # Header
    col_width = 12
    header = f"| {'Ablation':<20} |"
    separator = f"|{'-' * 22}|"
    for col in key_cols:
        header += f" {col:>{col_width}} |"
        separator += f"{'-' * (col_width + 2)}|"

    header += f" {'Avg F1':>{col_width}} |"
    separator += f"{'-' * (col_width + 2)}|"

    print("\n" + "=" * 60)
    print("Ablation Comparison (sorted by Avg F1)")
    print("=" * 60)
    print(header)
    print(separator)

    for name in sorted_names:
        row = all_results[name]
        line = f"| {name:<20} |"

        for col in key_cols:
            val = row.get(col)
            if isinstance(val, (int, float)):
                marker = " *" if col in best_vals and abs(val - best_vals[col]) < 1e-6 else "  "
                # Show delta from default
                default_val = default_row.get(col)
                if isinstance(default_val, (int, float)) and name != "default":
                    delta = val - default_val
                    cell = f"{val:.4f}({delta:+.3f})"
                else:
                    cell = f"{val:.4f}"
                line += f" {cell:>{col_width}}{marker}|"
            else:
                line += f" {'--':>{col_width}}  |"

        avg_f1 = _avg_f1_from_row(row)
        line += f" {avg_f1:>{col_width}.4f}  |"
        print(line)

    print(separator)
    print("* = best in column\n")


def _print_summary(sorted_names: list[str], all_results: dict[str, dict]) -> None:
    """Print a brief summary of key ablation findings."""
    print("Key Findings:")
    print("-" * 40)

    default = all_results.get("default")
    if default is None:
        print("  (default baseline not found; cannot compute deltas)")
        return

    default_f1 = _avg_f1_from_row(default)
    print(f"  Default baseline Avg F1: {default_f1:.4f}")

    # Find biggest improvement and biggest degradation
    best_name, best_delta = None, -float("inf")
    worst_name, worst_delta = None, float("inf")

    for name in sorted_names:
        if name == "default":
            continue
        row = all_results[name]
        avg_f1 = _avg_f1_from_row(row)
        delta = avg_f1 - default_f1
        if delta > best_delta:
            best_delta = delta
            best_name = name
        if delta < worst_delta:
            worst_delta = delta
            worst_name = name

    if best_name is not None:
        print(f"  Largest improvement:  {best_name} ({best_delta:+.4f})")
    if worst_name is not None:
        print(f"  Largest degradation:  {worst_name} ({worst_delta:+.4f})")

    # Show impact of each architectural choice
    print("\n  Component Impact (delta from default):")
    for spec in ABLATION_MATRIX:
        row = all_results.get(spec.name)
        if row is None:
            continue
        avg_f1 = _avg_f1_from_row(row)
        delta = avg_f1 - default_f1
        direction = "+" if delta >= 0 else ""
        print(f"    {spec.name:<20s}  {direction}{delta:.4f}  ({spec.param_path}={spec.value})")
    print()


def _avg_f1_from_row(row: dict) -> float:
    """Compute average F1 across benchmarks from a result row."""
    f1_vals = [v for k, v in row.items() if k.endswith("_f1") and isinstance(v, (int, float))]
    return sum(f1_vals) / max(len(f1_vals), 1)


def _fmt_val(val: Any) -> str:
    """Format a metric value for display."""
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AdaMem Ablation Study Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/step4_ablation.py --generate_configs
  python experiments/step4_ablation.py --run K_16
  python experiments/step4_ablation.py --run all
  python experiments/step4_ablation.py --collect
        """,
    )
    parser.add_argument(
        "--generate_configs",
        action="store_true",
        help="Generate YAML configs for all ablations under experiments/configs/ablations/.",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Run a specific ablation by name (e.g., K_16, no_film) or 'all' to run everything. "
            f"Available: {', '.join(s.name for s in ABLATION_MATRIX)}"
        ),
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Collect results from all ablation runs and generate comparison tables.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all ablation experiments in the matrix.",
    )
    return parser.parse_args()


def cmd_list() -> None:
    """Print the full ablation matrix."""
    print(f"\n{'Name':<20s} {'Parameter':<40s} {'Value':>10s} {'Default':>10s}")
    print("-" * 85)
    for spec in ABLATION_MATRIX:
        print(f"{spec.name:<20s} {spec.param_path:<40s} {str(spec.value):>10s} {str(spec.default_value):>10s}")
    print(f"\nTotal: {len(ABLATION_MATRIX)} ablation experiments\n")


def main() -> None:
    args = parse_args()

    if args.list:
        cmd_list()
        return

    if args.generate_configs:
        cmd_generate_configs()
        return

    if args.run is not None:
        # Validate ablation name
        valid_names = {"all", "default"} | {s.name for s in ABLATION_MATRIX}
        if args.run not in valid_names:
            logger.error(
                "Unknown ablation '%s'. Valid names: %s",
                args.run,
                ", ".join(sorted(valid_names)),
            )
            sys.exit(1)
        cmd_run(args.run)
        return

    if args.collect:
        cmd_collect()
        return

    # No action specified
    logger.error("No action specified. Use --generate_configs, --run NAME, or --collect.")
    sys.exit(1)


if __name__ == "__main__":
    main()
