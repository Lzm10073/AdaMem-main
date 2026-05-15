#!/usr/bin/env python3
"""
Merge per-benchmark evaluation JSON files into a single all_results.json
and print a summary table.

Usage:
    python scripts/merge_results.py                        # default: results/
    python scripts/merge_results.py --results_dir results/  # explicit
"""

import argparse
import json
import math
from pathlib import Path


# Benchmarks to look for (in display order)
BENCHMARKS = [
    "longbench_multidoc",
    "hotpotqa",
    "musique",
    "needle-in-haystack",
    "longbench_summarization",
    "longbench_singledoc",
    "longbench",
    "narrativeqa",
]


def merge(results_dir: Path) -> dict:
    """Merge individual benchmark JSONs into a combined dict."""
    combined = {}

    for f in sorted(results_dir.glob("*.json")):
        # Skip legacy duplicates and the output file itself
        if "_results" in f.stem or f.stem == "all_results":
            continue
        with open(f) as fh:
            d = json.load(fh)
        name = d.get("benchmark", f.stem)
        combined[name] = {k: v for k, v in d.items() if k != "per_sample"}

    return combined


def fmt(v: float) -> str:
    if v != v or v is None:  # NaN or None
        return "     -"
    return f"{v:>6.3f}"


def print_table(combined: dict) -> None:
    """Print a formatted summary table."""
    header = (
        f"{'Benchmark':<28} {'N':>5} {'F1':>7} {'EM':>7} "
        f"{'R-1':>7} {'R-L':>7} {'Time':>8}"
    )
    print()
    print("=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)
    print(header)
    print("-" * 75)

    # Print in preferred order, then any extras
    printed = set()
    for name in BENCHMARKS:
        if name in combined:
            _print_row(name, combined[name])
            printed.add(name)
    for name, data in combined.items():
        if name not in printed:
            _print_row(name, data)

    print("=" * 75)

    # Print needle-in-haystack depth breakdown if present
    for name, data in combined.items():
        if "depth_breakdown" in data:
            print(f"\nNeedle-in-Haystack depth breakdown:")
            print(f"  {'Context/Depth':<30} {'EM':>7} {'F1':>7}")
            print("  " + "-" * 46)
            for key, vals in sorted(data["depth_breakdown"].items()):
                print(f"  {key:<30} {fmt(vals['em'])} {fmt(vals['f1'])}")


def _print_row(name: str, data: dict) -> None:
    m = data.get("metrics", {})
    n = data.get("n_samples", 0)
    elapsed = data.get("elapsed_seconds", 0.0)
    print(
        f"{name:<28} {n:>5} {fmt(m.get('f1', float('nan')))} "
        f"{fmt(m.get('em', float('nan')))} {fmt(m.get('rouge1', float('nan')))} "
        f"{fmt(m.get('rougeL', float('nan')))} {elapsed:>7.1f}s"
    )


def main():
    parser = argparse.ArgumentParser(description="Merge benchmark results")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/",
        help="Directory containing per-benchmark JSON files.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist.")
        return

    combined = merge(results_dir)
    if not combined:
        print(f"No benchmark results found in {results_dir}")
        return

    # Save merged file
    out = results_dir / "all_results.json"
    with open(out, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"Merged {len(combined)} benchmarks into {out}")

    # Print table
    print_table(combined)


if __name__ == "__main__":
    main()
