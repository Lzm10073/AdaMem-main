#!/usr/bin/env python3
"""AdaMem Analysis and Visualization.

Generates figures and tables for understanding model behavior:
  1. Cross-attention heatmaps
  2. Slot diversity analysis
  3. Compression vs quality curves
  4. Per-benchmark result breakdown
  5. Ablation summary table (LaTeX)
  6. Memory token t-SNE visualization

Usage:
    python experiments/step6_analysis.py --checkpoint outputs/phase2/final/ --output_dir results/analysis/
    python experiments/step6_analysis.py --checkpoint outputs/phase2/final/ --analysis all
    python experiments/step6_analysis.py --analysis ablation_table --ablation_dir results/ablations/
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("adamem.analysis")

# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: torch.device) -> Any:
    """Load an AdaMem model from a checkpoint."""
    from adamem.config import ModelConfig
    from adamem.models.adamem import AdaMem
    from adamem.utils.misc import count_parameters

    logger.info("Loading checkpoint from %s", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_config = ckpt.get("config")
    if model_config is None:
        logger.warning("No config in checkpoint, using defaults")
        model_config = ModelConfig()

    if not isinstance(model_config, ModelConfig):
        model_config = ModelConfig(**model_config) if isinstance(model_config, dict) else model_config

    model = AdaMem(model_config)
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model.setup_llm(llm_name_or_path=model_config.base_llm, freeze=True, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)
    model.train(False)

    logger.info("Model loaded. %s", count_parameters(model))
    return model


def _create_dummy_batch(model: Any, device: torch.device, n_samples: int = 4) -> dict:
    """Create a dummy batch of tokenized data for analysis.

    In a real setting this would load from a dataset; here we generate
    synthetic inputs to demonstrate the analysis pipeline.
    """
    tokenizer = model.tokenizer
    chunk_size = model.config.chunk_encoder.chunk_size
    n_chunks = 8  # Create context with 8 chunks

    context_len = chunk_size * n_chunks
    query_len = 32

    # Generate random token IDs within vocabulary range
    vocab_size = tokenizer.vocab_size
    context_ids = torch.randint(1, vocab_size, (n_samples, context_len), device=device)
    context_mask = torch.ones_like(context_ids)
    query_ids = torch.randint(1, vocab_size, (n_samples, query_len), device=device)
    query_mask = torch.ones_like(query_ids)

    return {
        "context_ids": context_ids,
        "context_mask": context_mask,
        "query_ids": query_ids,
        "query_mask": query_mask,
    }


def _run_forward(model: Any, batch: dict) -> Any:
    """Run model forward pass and return AdaMemOutput."""
    with torch.no_grad():
        output = model(
            context_ids=batch["context_ids"],
            context_mask=batch["context_mask"],
            query_ids=batch["query_ids"],
            query_mask=batch["query_mask"],
        )
    return output


# ---------------------------------------------------------------------------
# 1. Cross-Attention Heatmap
# ---------------------------------------------------------------------------

def analysis_cross_attention_heatmap(
    model: Any,
    device: torch.device,
    output_dir: Path,
    n_samples: int = 4,
) -> None:
    """Plot cross-attention heatmaps: K latent slots x M memory positions."""
    logger.info("Generating cross-attention heatmaps...")

    batch = _create_dummy_batch(model, device, n_samples=n_samples)
    output = _run_forward(model, batch)

    cross_attn = output.cross_attn_weights  # [B, K, M]
    if cross_attn is None:
        logger.warning("No cross-attention weights available; skipping heatmap.")
        return

    cross_attn = cross_attn.cpu().float().numpy()
    B, K, M = cross_attn.shape

    # Plot a heatmap for each sample
    n_plot = min(B, 4)
    fig, axes = plt.subplots(1, n_plot, figsize=(5 * n_plot, 6), squeeze=False)

    for i in range(n_plot):
        ax = axes[0, i]
        im = ax.imshow(cross_attn[i], aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xlabel("Memory Position (M)")
        ax.set_ylabel("Latent Slot (K)")
        ax.set_title(f"Sample {i}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Cross-Attention Weights: Latent Slots vs Memory Positions", fontsize=14)
    plt.tight_layout()

    _save_figure(fig, output_dir / "cross_attention_heatmap")
    logger.info("Cross-attention heatmap saved.")


# ---------------------------------------------------------------------------
# 2. Slot Diversity Analysis
# ---------------------------------------------------------------------------

def analysis_slot_diversity(
    model: Any,
    device: torch.device,
    output_dir: Path,
    n_samples: int = 8,
) -> None:
    """Analyze diversity of latent slot attention patterns.

    - Entropy histogram per slot
    - Pairwise cosine similarity matrix between slots
    """
    logger.info("Generating slot diversity analysis...")

    batch = _create_dummy_batch(model, device, n_samples=n_samples)
    output = _run_forward(model, batch)

    cross_attn = output.cross_attn_weights  # [B, K, M]
    if cross_attn is None:
        logger.warning("No cross-attention weights available; skipping diversity analysis.")
        return

    cross_attn = cross_attn.cpu().float()
    B, K, M = cross_attn.shape

    # --- Entropy per slot ---
    # Clamp to avoid log(0)
    w = cross_attn.clamp(min=1e-8)
    entropy = -(w * w.log()).sum(dim=-1)  # [B, K]
    entropy_np = entropy.numpy().flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of entropies
    ax = axes[0]
    ax.hist(entropy_np, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Entropy (nats)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Slot Attention Entropy")
    ax.axvline(entropy_np.mean(), color="red", linestyle="--", label=f"Mean={entropy_np.mean():.2f}")
    max_entropy = np.log(M)
    ax.axvline(max_entropy, color="green", linestyle=":", label=f"Max possible={max_entropy:.2f}")
    ax.legend()

    # --- Pairwise cosine similarity between slots ---
    # Average attention patterns across the batch: [K, M]
    avg_attn = cross_attn.mean(dim=0)  # [K, M]
    # Normalize rows
    norms = avg_attn.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    avg_attn_normed = avg_attn / norms
    cos_sim = (avg_attn_normed @ avg_attn_normed.T).numpy()  # [K, K]

    ax = axes[1]
    im = ax.imshow(cos_sim, cmap="RdYlBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xlabel("Latent Slot")
    ax.set_ylabel("Latent Slot")
    ax.set_title("Pairwise Cosine Similarity Between Slots")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Slot Diversity Analysis", fontsize=14)
    plt.tight_layout()

    _save_figure(fig, output_dir / "slot_diversity")
    logger.info("Slot diversity analysis saved.")


# ---------------------------------------------------------------------------
# 3. Compression vs Quality Curve
# ---------------------------------------------------------------------------

def analysis_compression_quality(
    output_dir: Path,
    ablation_dir: Path | None = None,
) -> None:
    """Plot K (number of latent slots) vs F1 to show quality-compression tradeoff.

    Reads results from ablation runs with different K values.
    """
    logger.info("Generating compression vs quality curve...")

    if ablation_dir is None:
        ablation_dir = PROJECT_ROOT / "results" / "ablations"

    if not ablation_dir.exists():
        logger.warning("Ablation results dir not found: %s. Generating placeholder.", ablation_dir)
        _plot_placeholder(output_dir / "compression_quality", "Compression vs Quality (no data)")
        return

    # Map ablation name -> K value
    k_mapping = {
        "K_16": 16,
        "default": 32,
        "K_64": 64,
        "K_128": 128,
    }

    k_values = []
    f1_values = []
    latency_values = []

    for name, k in sorted(k_mapping.items(), key=lambda x: x[1]):
        result_dir = ablation_dir / name
        if not result_dir.exists():
            logger.info("  Skipping %s (no results)", name)
            continue

        # Collect average F1 across benchmarks
        f1_list = []
        for bench_file in result_dir.glob("*_results.json"):
            try:
                with open(bench_file) as f:
                    data = json.load(f)
                f1_val = data.get("metrics", {}).get("f1")
                if f1_val is not None:
                    f1_list.append(f1_val)
            except (json.JSONDecodeError, KeyError):
                pass

        if f1_list:
            k_values.append(k)
            f1_values.append(np.mean(f1_list))

            # Check for latency data
            latency_file = result_dir / "latency.json"
            if latency_file.exists():
                with open(latency_file) as f:
                    lat_data = json.load(f)
                latency_values.append(lat_data.get("mean_ms", None))
            else:
                latency_values.append(None)

    if not k_values:
        logger.warning("No K-ablation results found. Generating placeholder.")
        _plot_placeholder(output_dir / "compression_quality", "Compression vs Quality (no data)")
        return

    has_latency = any(v is not None for v in latency_values)
    n_plots = 2 if has_latency else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    # F1 curve
    ax = axes[0]
    ax.plot(k_values, f1_values, "o-", color="steelblue", linewidth=2, markersize=8)
    for k, f1 in zip(k_values, f1_values):
        ax.annotate(f"K={k}", (k, f1), textcoords="offset points", xytext=(0, 10), ha="center")
    ax.set_xlabel("K (Number of Latent Memory Tokens)")
    ax.set_ylabel("Average F1")
    ax.set_title("Quality vs Compression")
    ax.set_xscale("log", base=2)
    ax.grid(True, alpha=0.3)

    # Latency curve (if available)
    if has_latency:
        ax = axes[1]
        valid = [(k, v) for k, v in zip(k_values, latency_values) if v is not None]
        if valid:
            ks, lats = zip(*valid)
            ax.plot(ks, lats, "s-", color="coral", linewidth=2, markersize=8)
            ax.set_xlabel("K (Number of Latent Memory Tokens)")
            ax.set_ylabel("Inference Latency (ms)")
            ax.set_title("Latency vs Compression")
            ax.set_xscale("log", base=2)
            ax.grid(True, alpha=0.3)

    fig.suptitle("Compression-Quality Tradeoff", fontsize=14)
    plt.tight_layout()

    _save_figure(fig, output_dir / "compression_quality")
    logger.info("Compression vs quality curve saved.")


# ---------------------------------------------------------------------------
# 4. Per-Benchmark Breakdown
# ---------------------------------------------------------------------------

def analysis_per_benchmark(
    output_dir: Path,
    results_dir: Path | None = None,
) -> None:
    """Generate a summary table of benchmark x metric, highlighting Group A vs Group B."""
    logger.info("Generating per-benchmark breakdown...")

    if results_dir is None:
        # Try multiple common result locations
        for candidate in [
            PROJECT_ROOT / "results",
            PROJECT_ROOT / "results" / "ablations" / "default",
        ]:
            if candidate.exists():
                results_dir = candidate
                break

    if results_dir is None or not results_dir.exists():
        logger.warning("Results directory not found. Generating placeholder.")
        _plot_placeholder(output_dir / "per_benchmark", "Per-Benchmark Breakdown (no data)")
        return

    # Collect results from JSON files
    benchmarks: dict[str, dict[str, float]] = {}
    for result_file in sorted(results_dir.glob("*_results.json")):
        try:
            with open(result_file) as f:
                data = json.load(f)
            bench_name = data.get("benchmark", result_file.stem)
            metrics = data.get("metrics", {})
            if metrics:
                benchmarks[bench_name] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        except (json.JSONDecodeError, KeyError):
            pass

    if not benchmarks:
        logger.warning("No benchmark results found. Generating placeholder.")
        _plot_placeholder(output_dir / "per_benchmark", "Per-Benchmark Breakdown (no data)")
        return

    group_a = {"longbench", "longbench_multidoc", "hotpotqa", "musique"}
    group_b = {"needle-in-haystack"}
    group_c = {"longbench_summarization", "narrativeqa"}
    group_d = {"longbench_singledoc"}

    # Collect all metric names
    all_metrics: list[str] = []
    for m_dict in benchmarks.values():
        for k in m_dict:
            if k not in all_metrics and k != "n":
                all_metrics.append(k)
    all_metrics.sort()

    # Build table data
    rows = []
    for bench_name in sorted(benchmarks.keys()):
        metrics = benchmarks[bench_name]
        if bench_name in group_a:
            group_label = "A"
        elif bench_name in group_b:
            group_label = "B"
        elif bench_name in group_c:
            group_label = "C"
        elif bench_name in group_d:
            group_label = "D"
        else:
            group_label = "-"
        row = {"benchmark": bench_name, "group": group_label}
        for m in all_metrics:
            row[m] = metrics.get(m)
        rows.append(row)

    # Print table
    print("\n" + "=" * 60)
    print("Per-Benchmark Results Breakdown")
    print("=" * 60)
    print(f"  Group A (distributed fusion): {group_a}")
    print(f"  Group B (exact recall): {group_b}")
    print(f"  Group C (global understanding): {group_c}")
    print(f"  Group D (sparse lookup): {group_d}")
    print()

    header = f"{'Benchmark':<15} {'Group':<6}"
    for m in all_metrics:
        header += f" {m:>10}"
    print(header)
    print("-" * len(header))

    for row in rows:
        line = f"{row['benchmark']:<15} {row['group']:<6}"
        for m in all_metrics:
            val = row.get(m)
            if isinstance(val, float):
                line += f" {val:>10.4f}"
            else:
                line += f" {'--':>10}"
        print(line)
    print()

    # Save as CSV
    csv_path = output_dir / "per_benchmark_breakdown.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["benchmark", "group"] + all_metrics)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info("Per-benchmark CSV saved to %s", csv_path)

    # Generate a bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(rows))
    width = 0.8 / max(len(all_metrics), 1)

    for i, m in enumerate(all_metrics):
        vals = [row.get(m, 0) or 0 for row in rows]
        ax.bar(x + i * width, vals, width, label=m, alpha=0.8)

    ax.set_xticks(x + width * len(all_metrics) / 2)
    ax.set_xticklabels([r["benchmark"] for r in rows], rotation=15)
    ax.set_ylabel("Score")
    ax.set_title("Per-Benchmark Results")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    _save_figure(fig, output_dir / "per_benchmark")
    logger.info("Per-benchmark chart saved.")


# ---------------------------------------------------------------------------
# 5. Ablation Summary Table (LaTeX)
# ---------------------------------------------------------------------------

def analysis_ablation_latex(
    output_dir: Path,
    ablation_dir: Path | None = None,
) -> None:
    """Generate a LaTeX-formatted ablation summary table."""
    logger.info("Generating LaTeX ablation table...")

    if ablation_dir is None:
        ablation_dir = PROJECT_ROOT / "results" / "ablations"

    csv_path = ablation_dir / "ablation_comparison.csv"
    if not csv_path.exists():
        logger.warning(
            "ablation_comparison.csv not found at %s. Run step4_ablation.py --collect first.",
            csv_path,
        )
        # Try to load from individual result dirs
        csv_path = None

    # Load data
    rows: list[dict[str, str]] = []

    if csv_path is not None and csv_path.exists():
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    else:
        # Build from individual directories
        if not ablation_dir.exists():
            logger.warning("Ablation dir not found. Writing placeholder LaTeX.")
            _write_placeholder_latex(output_dir / "ablation_table.tex")
            return

        for d in sorted(ablation_dir.iterdir()):
            if not d.is_dir():
                continue
            row = {"name": d.name}
            for result_file in d.glob("*_results.json"):
                try:
                    with open(result_file) as f:
                        data = json.load(f)
                    bench = data.get("benchmark", "")
                    for mk, mv in data.get("metrics", {}).items():
                        row[f"{bench}_{mk}"] = f"{mv:.4f}" if isinstance(mv, float) else str(mv)
                except (json.JSONDecodeError, KeyError):
                    pass
            rows.append(row)

    if not rows:
        logger.warning("No ablation data found. Writing placeholder LaTeX.")
        _write_placeholder_latex(output_dir / "ablation_table.tex")
        return

    # Determine columns to include in the LaTeX table
    # Focus on F1 and EM metrics
    all_cols = set()
    for row in rows:
        all_cols.update(row.keys())
    metric_cols = sorted(c for c in all_cols if c.endswith("_f1") or c.endswith("_em"))
    if not metric_cols:
        metric_cols = sorted(c for c in all_cols if c != "name")[:6]

    # Generate LaTeX
    latex_lines = []
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Ablation study results. Best values in \\textbf{bold}.}")
    latex_lines.append("\\label{tab:ablation}")
    latex_lines.append(f"\\begin{{tabular}}{{l{'c' * len(metric_cols)}}}")
    latex_lines.append("\\toprule")

    # Header
    header_parts = ["Configuration"]
    for col in metric_cols:
        # Clean up column name: "longbench_f1" -> "LB F1"
        parts = col.split("_")
        bench_short = {
            "longbench": "LB",
            "hotpotqa": "HQA",
            "narrativeqa": "NQA",
        }.get(parts[0], parts[0][:3].upper())
        metric_short = parts[-1].upper()
        header_parts.append(f"{bench_short} {metric_short}")

    latex_lines.append(" & ".join(header_parts) + " \\\\")
    latex_lines.append("\\midrule")

    # Find best value for each column (for bolding)
    best_per_col: dict[str, float] = {}
    for col in metric_cols:
        vals = []
        for row in rows:
            try:
                vals.append(float(row.get(col, "0")))
            except ValueError:
                pass
        if vals:
            best_per_col[col] = max(vals)

    # Data rows
    for row in rows:
        name = row.get("name", "")
        # Escape underscores for LaTeX
        name_tex = name.replace("_", "\\_")
        parts = [name_tex]

        for col in metric_cols:
            val_str = row.get(col, "--")
            try:
                val_f = float(val_str)
                is_best = col in best_per_col and abs(val_f - best_per_col[col]) < 1e-6
                formatted = f"{val_f:.3f}"
                if is_best:
                    formatted = f"\\textbf{{{formatted}}}"
                parts.append(formatted)
            except ValueError:
                parts.append(val_str if val_str else "--")

        latex_lines.append(" & ".join(parts) + " \\\\")

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    latex_path = output_dir / "ablation_table.tex"
    with open(latex_path, "w") as f:
        f.write(latex_text)

    print("\nGenerated LaTeX Table:")
    print("-" * 40)
    print(latex_text)
    print()

    logger.info("LaTeX table saved to %s", latex_path)


def _write_placeholder_latex(path: Path) -> None:
    """Write a placeholder LaTeX table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    placeholder = (
        "% Placeholder -- no ablation data available yet.\n"
        "% Run experiments/step4_ablation.py --run all && --collect first.\n"
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Ablation study results (placeholder).}\n"
        "\\label{tab:ablation}\n"
        "\\begin{tabular}{lc}\n"
        "\\toprule\n"
        "Configuration & F1 \\\\\n"
        "\\midrule\n"
        "default & -- \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    with open(path, "w") as f:
        f.write(placeholder)
    logger.info("Placeholder LaTeX table written to %s", path)


# ---------------------------------------------------------------------------
# 6. Memory Token t-SNE
# ---------------------------------------------------------------------------

def analysis_tsne(
    model: Any,
    device: torch.device,
    output_dir: Path,
    n_queries: int = 6,
) -> None:
    """Visualize memory tokens via t-SNE.

    Run multiple different queries through the same context to see how
    query conditioning produces different memory token configurations.
    """
    logger.info("Generating memory token t-SNE visualization...")

    try:
        from sklearn.manifold import TSNE  # type: ignore[import-untyped]
    except ImportError:
        logger.warning("scikit-learn is required for t-SNE. Install with: pip install scikit-learn")
        _plot_placeholder(output_dir / "memory_tsne", "t-SNE (scikit-learn not installed)")
        return

    tokenizer = model.tokenizer
    chunk_size = model.config.chunk_encoder.chunk_size
    n_chunks = 8
    context_len = chunk_size * n_chunks

    # Create a single shared context
    vocab_size = tokenizer.vocab_size
    shared_context = torch.randint(1, vocab_size, (1, context_len), device=device)
    shared_context_mask = torch.ones_like(shared_context)

    # Encode context once (this is query-independent)
    with torch.no_grad():
        coarse_memory = model.encode_context(shared_context, shared_context_mask)
        # Expand for all queries
        coarse_memory = coarse_memory.expand(n_queries, -1, -1)

    # Create different queries
    query_len = 32
    all_query_ids = torch.randint(1, vocab_size, (n_queries, query_len), device=device)
    all_query_mask = torch.ones_like(all_query_ids)

    # Run resampling for each query
    with torch.no_grad():
        resampler_out = model.resample(
            coarse_memory=coarse_memory,
            query_ids=all_query_ids,
            query_mask=all_query_mask,
        )

    memory_tokens = resampler_out.memory_tokens.cpu().float().numpy()  # [n_queries, K, D]
    n_q, K, D = memory_tokens.shape

    # Reshape to [n_queries * K, D] for t-SNE
    all_tokens = memory_tokens.reshape(-1, D)
    labels = np.repeat(np.arange(n_q), K)  # query index for each token

    # Run t-SNE
    perplexity = min(30, len(all_tokens) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    embeddings_2d = tsne.fit_transform(all_tokens)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.cm.tab10
    for q_idx in range(n_q):
        mask = labels == q_idx
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            c=[cmap(q_idx)],
            label=f"Query {q_idx}",
            alpha=0.7,
            s=40,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"Memory Token t-SNE (K={K}, {n_q} queries, shared context)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()

    _save_figure(fig, output_dir / "memory_tsne")
    logger.info("Memory token t-SNE saved.")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _save_figure(fig: plt.Figure, path_stem: Path) -> None:
    """Save a matplotlib figure as both PNG and PDF."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_stem) + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(str(path_stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved: %s.png / .pdf", path_stem)


def _plot_placeholder(path_stem: Path, title: str) -> None:
    """Generate a placeholder figure when data is not available."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, "No data available", ha="center", va="center", fontsize=14, color="gray")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _save_figure(fig, path_stem)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ANALYSIS_REGISTRY = {
    "heatmap": "Cross-attention heatmap (requires checkpoint)",
    "diversity": "Slot diversity analysis (requires checkpoint)",
    "compression": "Compression vs quality curve (requires ablation results)",
    "benchmark": "Per-benchmark breakdown (requires results)",
    "ablation_table": "LaTeX ablation summary table (requires ablation results)",
    "tsne": "Memory token t-SNE (requires checkpoint)",
    "all": "Run all analyses",
}


def parse_args() -> argparse.Namespace:
    analyses_help = "\n".join(f"  {k:<18s} {v}" for k, v in ANALYSIS_REGISTRY.items())

    parser = argparse.ArgumentParser(
        description="AdaMem Analysis and Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available analyses:\n{analyses_help}",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (required for heatmap, diversity, tsne).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/analysis",
        help="Directory to save analysis outputs.",
    )
    parser.add_argument(
        "--analysis",
        type=str,
        nargs="+",
        default=["all"],
        help=f"Which analyses to run. Options: {', '.join(ANALYSIS_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--ablation_dir",
        type=str,
        default=None,
        help="Path to ablation results directory (for compression, ablation_table).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Path to results directory (for benchmark breakdown).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for model inference (auto-detected if not specified).",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=4,
        help="Number of samples for model-based analyses.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ablation_dir = Path(args.ablation_dir) if args.ablation_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None

    analyses = set(args.analysis)
    if "all" in analyses:
        analyses = set(ANALYSIS_REGISTRY.keys()) - {"all"}

    # Determine which analyses need the model
    model_analyses = {"heatmap", "diversity", "tsne"}
    needs_model = bool(analyses & model_analyses)

    model = None
    device = None

    if needs_model:
        if args.checkpoint is None:
            logger.error(
                "A --checkpoint is required for analyses: %s",
                ", ".join(sorted(analyses & model_analyses)),
            )
            sys.exit(1)

        from adamem.utils.misc import get_device

        if args.device is not None:
            device = torch.device(args.device)
        else:
            device = get_device()

        model = load_model(args.checkpoint, device)

    # Run requested analyses
    if "heatmap" in analyses:
        analysis_cross_attention_heatmap(model, device, output_dir, n_samples=args.n_samples)

    if "diversity" in analyses:
        analysis_slot_diversity(model, device, output_dir, n_samples=args.n_samples)

    if "compression" in analyses:
        analysis_compression_quality(output_dir, ablation_dir=ablation_dir)

    if "benchmark" in analyses:
        analysis_per_benchmark(output_dir, results_dir=results_dir)

    if "ablation_table" in analyses:
        analysis_ablation_latex(output_dir, ablation_dir=ablation_dir)

    if "tsne" in analyses:
        analysis_tsne(model, device, output_dir, n_queries=6)

    logger.info("All requested analyses complete. Output dir: %s", output_dir)


if __name__ == "__main__":
    main()
