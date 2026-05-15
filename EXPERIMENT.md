# AdaMem Experiment Guide

Complete guide for reproducing all experiments, from environment setup to paper-ready results.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Step 0: Sanity Checks](#2-step-0-sanity-checks)
3. [Step 1: Phase 1 — Memory Pretraining](#3-step-1-phase-1--memory-pretraining)
4. [Step 2: Phase 2 — Task Fine-tuning](#4-step-2-phase-2--task-fine-tuning)
5. [Step 3: Evaluation](#5-step-3-evaluation)
6. [Step 4: Ablation Studies](#6-step-4-ablation-studies)
7. [Step 5: Baselines](#7-step-5-baselines)
8. [Step 6: Analysis & Visualization](#8-step-6-analysis--visualization)
9. [Step 7: Adaptive Budget Memory](#9-step-7--adaptive-budget-memory)
10. [Full Pipeline (run_all.sh)](#10-full-pipeline)
11. [Experiment Tracking](#11-experiment-tracking)
12. [Expected Results](#12-expected-results)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Prerequisites

### 1.1 Hardware Requirements

| Setup | Phase 1 (Pretrain) | Phase 2 (Finetune) | Evaluation | Ablations |
|-------|-------------------|-------------------|------------|-----------|
| **Dev/Debug** | 1× GPU 16GB | 1× GPU 16GB | 1× GPU 16GB | — |
| **Pilot** (Qwen2.5-0.5B) | 1× A100 40GB | 1× A100 40GB | 1× A100 40GB | 1× A100 40GB |
| **Full** (Qwen2.5-0.5B) | 1× A100 80GB | 1× A100 80GB | 1× A100 40GB | 4× A100 80GB |
| **Scale** (Qwen2.5-1.5B) | 2× A100 80GB | 2× A100 80GB | 1× A100 80GB | 8× A100 80GB |

**Estimated time** (Qwen2.5-0.5B, single A100-80GB):
- Phase 1 pilot (10M tokens): ~1 hour
- Phase 1 full (2B tokens): ~3-5 days
- Phase 2 (LongBench): ~6-12 hours
- Full evaluation: ~2-4 hours
- All ablations: ~5-7 days (parallelizable)
- All baselines: ~2-4 hours

### 1.2 Environment Setup

```bash
# 1. Clone and install
git clone <repo_url> && cd AdaMem
pip install -e ".[dev,eval]"

# 2. Verify installation
python -c "from adamem.models import AdaMem; print('OK')"
python -m pytest tests/ -v

# 3. Login to HuggingFace (for gated models + datasets)
huggingface-cli login

# 4. (Optional) Setup Weights & Biases
wandb login
```

**Python**: ≥ 3.10
**PyTorch**: ≥ 2.1.0 (with CUDA 12.1+ for A100)
**Key dependencies**: transformers, datasets, accelerate, einops, wandb

### 1.3 Data Preparation

```bash
python experiments/prepare_data.py --output_dir data/
```

This downloads and verifies:

| Dataset | Purpose | Size | Split |
|---------|---------|------|-------|
| FineWeb (sample-10BT) | Phase 1 pretraining | ~10B tokens (streaming) | train |
| THUDM/LongBench | Phase 2 fine-tuning + eval | ~5K examples | test |
| hotpot_qa (distractor) | Eval: multi-hop reasoning | ~7K examples | validation |
| narrativeqa | Eval: narrative understanding | ~10K examples | test |

**Storage**: FineWeb is streamed (no local storage needed). Other datasets require ~2GB total.

**Data flow diagram:**
```
Phase 1:  FineWeb (streaming) → PretrainingDataset → chunk → [context | continuation]
Phase 2:  LongBench (cached)  → TaskDataset        → chunk → [context | query | answer]
Eval:     All benchmarks      → BenchmarkRunner     → generate → metrics
```

---

## 2. Step 0: Sanity Checks

**Purpose**: Verify the full pipeline works before committing GPU hours.

```bash
python experiments/step0_sanity_check.py --model_name Qwen/Qwen2.5-0.5B
```

### What it checks:

| # | Check | Pass Criteria | Time |
|---|-------|---------------|------|
| 1 | Model construction | No errors, param counts printed | <30s |
| 2 | Forward pass | Output shapes match expectations | <10s |
| 3 | Gradient flow | All trainable params have non-zero gradients | <10s |
| 4 | Single-sample overfit | Loss decreases by >50% over 200 steps | ~2 min |
| 5 | Perplexity baselines | no-memory > random-memory ≈ adamem-memory | ~1 min |
| 6 | Coarse memory caching | encode_context() is deterministic | <10s |

### Expected output:

```
=== AdaMem Sanity Checks ===
Model: Qwen/Qwen2.5-0.5B | d_model=896 | K=32 | S=2 | P=256

[1/6] Model Construction .......... PASS  (Trainable: 42.3M / Total: 536.1M)
[2/6] Forward Pass ................. PASS  (logits: [2, 96, 151936])
[3/6] Gradient Flow ................ PASS  (48/48 params have gradients)
[4/6] Single-Sample Overfit ........ PASS  (loss: 11.23 → 2.41, -78.5%)
[5/6] Perplexity Baselines ......... PASS
      No-memory:     342.1
      Random-memory: 298.7
      AdaMem-memory: 301.2  (untrained, expected ~ random)
[6/6] Cache Determinism ............ PASS  (max diff: 0.0)

Result: 6/6 PASSED
```

### Decision point:
- All 6 pass → proceed to Step 1
- Check 4 fails (loss doesn't decrease) → debug gradient flow, check LR
- Check 5 shows NaN → check dtype/device compatibility
- If running on CPU (no GPU): checks still work but slower; overfit test may need more steps

---

## 3. Step 1: Phase 1 — Memory Pretraining

**Objective**: Train ChunkEncoder + LatentResampler to preserve information from long context.

**Loss**: L = L_continuation + α × L_teacher_distill

### 3.1 Pilot Run (recommended first)

```bash
python experiments/step1_pretrain.py --config experiments/configs/pilot.yaml --pilot
```

| Setting | Value |
|---------|-------|
| Data | FineWeb, 10M tokens |
| Steps | 1,000 |
| Batch size | 4 |
| Context length | 2,048 tokens |
| Expected time | ~1 hour on A100 |

**What to look for:**
- Loss should decrease steadily from ~10-12 to ~5-7
- L_continuation should decrease (the model is learning to compress)
- L_distill may initially increase then decrease (normal)
- No NaN/Inf losses
- GPU memory usage should be stable

### 3.2 Main Pretraining

```bash
python experiments/step1_pretrain.py --config experiments/configs/pretrain.yaml
```

| Setting | Value |
|---------|-------|
| Data | FineWeb, up to 2B tokens |
| Steps | 50,000 |
| Batch size | 8 |
| Grad accumulation | 4 (effective batch = 32) |
| Context length | 4,096 tokens |
| LR | 3e-4 with warmup 500 steps |
| α (distill weight) | 0.5 |
| Expected time | ~3-5 days on A100-80GB |

### 3.3 Teacher Distillation Strategy

Phase 1 uses **online teacher distillation**:

```
Each training step:
  1. Student path: context → ChunkEncoder → Resampler → K memory tokens → LLM → student_logits
  2. Teacher path: [full context; query] → frozen LLM → teacher_logits (at query positions)
  3. KL(teacher || student) on continuation positions
```

The teacher is the same frozen LLM seeing the full context. This costs ~1.5× compute vs. student-only training but requires no pre-computation or storage.

### 3.4 Metrics to Collect

| Metric | Logged at | Purpose |
|--------|-----------|---------|
| train/loss | Every 50 steps | Total loss convergence |
| train/continuation_loss | Every 50 steps | NLL on continuation |
| train/distill_loss | Every 50 steps | KL from teacher |
| train/lr | Every 50 steps | LR schedule verification |
| eval/loss | Every 500 steps | Generalization check |
| train/tokens_per_sec | Every 50 steps | Throughput monitoring |

### 3.5 Checkpoint Selection

After Phase 1 completes:
- Use the **final** checkpoint (not necessarily the lowest eval loss — we care about downstream task performance)
- Phase 1 is about learning good representations, not achieving lowest perplexity
- Checkpoints saved at: `outputs/pretrain/ckpt-{N}/` and `outputs/pretrain/final/`

### 3.6 Key Decisions

| Decision | Recommendation | Rationale |
|----------|---------------|-----------|
| Use distillation? | Yes (α=0.5) | Forces memory to encode what the LLM actually uses |
| Context length | 4096 | Balance between compression ratio and training speed |
| Freeze LLM? | Yes | Prevent co-adaptation; force encoder to learn |
| When to stop early | If eval loss plateaus for >5K steps | Diminishing returns |

---

## 4. Step 2: Phase 2 — Task Fine-tuning

**Objective**: Adapt memory for QA tasks with answer supervision.

**Loss**: L = L_answer + β × L_contrastive + γ × L_diversity

### 4.1 LongBench Fine-tuning

```bash
python experiments/step2_finetune.py \
    --config experiments/configs/finetune_longbench.yaml \
    --checkpoint outputs/pretrain/final/
```

| Setting | Value |
|---------|-------|
| Data | THUDM/LongBench (multi-doc QA subsets) |
| Steps | 5,000-10,000 |
| Batch size | 2-4 |
| Grad accumulation | 8 (effective batch = 16-32) |
| Context length | 8,192 tokens |
| LR | 1e-4 |
| β (contrastive) | 0.1 |
| γ (diversity) | 0.01 |
| Expected time | ~6-12 hours on A100 |

Implementation note:
- Phase 2 now uses a proper autoregressive decoder prompt: the resampler is conditioned on the question only, while the decoder is teacher-forced with `[question; answer]` and loss masked to answer tokens. This is the canonical setup to preserve answer-only supervision without breaking sequence lengths.

### 4.2 Contrastive Loss Setup

The contrastive loss encourages the resampler to focus on chunks containing the answer:

```
For each (context, query, answer):
  1. Find which chunks contain the answer tokens → answer_chunk_idx
  2. Map chunk indices to coarse memory positions → positive_mask [B, M]
     (Each chunk i maps to S memory positions: i*S, i*S+1, ..., i*S+S-1)
  3. InfoNCE: memory positions in positive_mask should have higher attention
```

### 4.3 Periodic Generation Evaluation

During fine-tuning, generate actual answers every eval_every steps:
- Compute F1 and EM on a held-out subset
- This is more informative than loss alone (loss can decrease while generation quality stagnates)
- Save best-F1 checkpoint separately

### 4.4 Metrics to Collect

| Metric | Purpose |
|--------|---------|
| train/answer_loss | NLL on answer tokens |
| train/contrastive_loss | InfoNCE — are attention weights focusing on relevant chunks? |
| train/diversity_loss | Entropy of attention — are slots diverse? |
| eval/f1 | Answer quality (generation-based) |
| eval/em | Exact match accuracy |

---

## 5. Step 3: Evaluation

**Objective**: Comprehensive evaluation across 4 benchmark groups.

```bash
# All benchmarks
python experiments/step3_evaluate.py --checkpoint outputs/phase2_longbench/final/ --benchmarks all

# Specific benchmark
python experiments/step3_evaluate.py --checkpoint outputs/phase2_longbench/final/ --benchmarks longbench

# With sample limit (for quick checks)
python experiments/step3_evaluate.py --checkpoint outputs/phase2_longbench/final/ --benchmarks all --max_samples 50
```

### 5.1 Benchmark Groups

| Group | Benchmarks | AdaMem Expectation | Why |
|-------|-----------|-------------------|-----|
| **A: Distributed Fusion** | LongBench multi-doc, HotpotQA, MuSiQue | Strong advantage | Query-adaptive memory excels at fusing weak evidence |
| **B: Exact Recall** | Needle-in-Haystack, Number extraction | Weaker | Lossy compression loses exact details |
| **C: Global Understanding** | LongBench summarization | Good | High redundancy tolerates compression |
| **D: Sparse Lookup** | Single-doc factoid QA | Competitive with RAG | Simple retrieval sufficient |

### 5.2 Metrics per Group

| Group | Primary Metric | Secondary |
|-------|---------------|-----------|
| A | F1 | EM |
| B | EM (exact recall) | — |
| C | ROUGE-L | ROUGE-1 |
| D | F1 | EM |

### 5.3 Needle-in-Haystack Protocol

Synthetic test to probe exact recall at different context depths:

```
Haystack: 4096 tokens of irrelevant text (repeated news articles)
Needle: "The secret verification code is ALPHA-7392."
Depths: [0%, 10%, 25%, 50%, 75%, 90%, 100%]
Query: "What is the secret verification code?"
Metric: Does the generated answer contain "ALPHA-7392"? (binary)
```

Run at multiple context lengths: 2K, 4K, 8K, 16K, 32K.
This produces a depth × length heatmap.

### 5.4 Output Format

Results saved as JSON:
```json
{
  "benchmark": "longbench",
  "split": "test",
  "n_samples": 200,
  "metrics": {
    "f1": 0.623,
    "em": 0.412,
    "rouge1": 0.587,
    "rougeL": 0.541
  },
  "per_sample": [
    {"prediction": "...", "reference": "...", "f1": 0.75},
    ...
  ]
}
```

---

## 6. Step 4: Ablation Studies

**Objective**: Validate each design decision's contribution.

### 6.1 Generate Ablation Configs

```bash
python experiments/step4_ablation.py --generate_configs
```

This creates configs in `experiments/configs/ablations/`:

### 6.2 Ablation Matrix

**Architecture ablations** (modify model, retrain from scratch):

| Ablation | Parameter | Variant | Default | Tests |
|----------|-----------|---------|---------|-------|
| K_16 | n_latents | 16 | 32 | Compression budget |
| K_64 | n_latents | 64 | 32 | Compression budget |
| K_128 | n_latents | 128 | 32 | Compression budget |
| S_1 | summary_per_chunk | 1 | 2 | Coarse memory granularity |
| S_4 | summary_per_chunk | 4 | 2 | Coarse memory granularity |
| P_128 | chunk_size | 128 | 256 | Local context window |
| P_512 | chunk_size | 512 | 256 | Local context window |
| no_film | resampler.type | cross_attn_only | film | **H1: Query-adaptiveness** |
| linear_proj | projection.type | linear | mlp | Alignment layer capacity |
| encoder_2L | n_layers (encoder) | 2 | 4 | Encoder depth |
| encoder_6L | n_layers (encoder) | 6 | 4 | Encoder depth |
| resampler_4L | n_layers (resampler) | 4 | 2 | Resampler depth |

**Training ablations** (vary loss weights, same architecture):

| Ablation | Parameter | Variant | Default | Tests |
|----------|-----------|---------|---------|-------|
| no_distill | α | 0.0 | 0.5 | Is distillation needed? |
| high_distill | α | 1.0 | 0.5 | Does more distillation help? |
| no_contrastive | β | 0.0 | 0.1 | Is contrastive loss needed? |
| no_diversity | γ | 0.0 | 0.01 | Is diversity reg needed? |

### 6.3 Ablation Training Protocol

Each ablation uses a **reduced schedule** for efficiency:
- Phase 1: 5,000 steps (vs. 50,000 full)
- Phase 2: 2,000 steps (vs. 10,000 full)
- Evaluate on LongBench with max_samples=200

This gives directional signal in ~2-4 hours per ablation instead of days.

### 6.4 Running Ablations

```bash
# Run a single ablation
python experiments/step4_ablation.py --run no_film

# Run all ablations (takes ~2-4 days on single GPU, parallelizable across GPUs)
python experiments/step4_ablation.py --run all

# Collect results into comparison table
python experiments/step4_ablation.py --collect
```

### 6.5 Critical Ablation: no_film

The most important ablation tests **H1** (query-adaptiveness matters):
- `no_film` removes FiLM conditioning → resampler becomes query-agnostic
- This directly compares against ICAE/AutoCompressor-style approaches
- **If no_film ≈ default**: query conditioning doesn't help, rethink the approach
- **If default >> no_film**: validates the core contribution

### 6.6 How to Interpret

| Result Pattern | Interpretation |
|---------------|----------------|
| default >> no_film on Group A | H1 confirmed: query-conditioning crucial for fusion tasks |
| default ≈ no_film on Group C | Expected: summarization doesn't need query-adaptation |
| K_128 > K_64 > K_32 > K_16 | More capacity = better, but diminishing returns expected |
| K_32 close to K_128 | K=32 is efficient; compression is effective |
| no_distill < default | Distillation helps; teacher guides useful information selection |
| no_contrastive < default on Group A | Contrastive loss helps focus on relevant evidence |

---

## 7. Step 5: Baselines

```bash
# Run all baselines on LongBench
python experiments/step5_baselines.py --baseline all --benchmark longbench --output_dir results/baselines/

# Run a specific baseline
python experiments/step5_baselines.py --baseline full_context --benchmark longbench
```

### 7.1 Baseline Descriptions

| # | Baseline | Description | Compute | Quality |
|---|----------|-------------|---------|---------|
| 1 | **full_context** | Feed entire context to LLM (truncate if exceeds max_len) | O(L) | Upper bound |
| 2 | **truncation** | Keep last N tokens that fit in LLM window | O(N) | Lower bound |
| 3 | **rag_bm25** | BM25 retrieve top-5 chunks, concat + query | O(5P) | Strong on Group D |
| 4 | **summary** | LLM summarizes context, then QA from summary | 2× O(L) | Good on Group C |

### 7.2 Comparison Table Format

```
Method          | Group A (F1) | Group B (EM) | Group C (R-L) | Group D (F1) | Avg
---------------------------------------------------------------------------
Full-context    | 0.72         | 0.85         | 0.61          | 0.68         | 0.72
AdaMem (K=32)   | 0.65         | 0.42         | 0.55          | 0.58         | 0.55
RAG BM25 (k=5)  | 0.48         | 0.72         | 0.35          | 0.65         | 0.55
Truncation      | 0.31         | 0.45         | 0.42          | 0.52         | 0.43
Summary         | 0.39         | 0.15         | 0.52          | 0.35         | 0.35
```

*Note: numbers above are hypothetical; actual results may differ.*

---

## 8. Step 6: Analysis & Visualization

```bash
python experiments/step6_analysis.py \
    --checkpoint outputs/phase2_longbench/final/ \
    --output_dir results/analysis/
```

### 8.1 Generated Outputs

| Output | File | Purpose |
|--------|------|---------|
| Cross-attention heatmap | `cross_attention_heatmap.pdf` | Shows which memory positions each latent slot attends to |
| Slot diversity | `slot_diversity.pdf` | Entropy histogram + pairwise similarity matrix |
| K vs Quality | `compression_quality.pdf` | Quality-compression tradeoff curve |
| Benchmark breakdown | `per_benchmark_breakdown.csv` | Per-benchmark results for paper |
| Ablation table | `ablation_table.tex` | LaTeX-formatted ablation results |
| Memory t-SNE | `memory_tsne.pdf` | How query conditioning changes memory token geometry |

### 8.2 Key Visualizations for the Paper

**Figure 1: Architecture diagram** — not generated by scripts (draw in Figma/TikZ)

**Figure 2: Cross-attention heatmap** — shows query-adaptive behavior
- Same context, different queries → different attention patterns
- Validates that FiLM conditioning produces meaningful modulation

**Figure 3: Compression-quality tradeoff** — K vs F1 curve
- Show that K=32 achieves good balance
- Compare with RAG at equivalent "token budget"

**Figure 4: Needle-in-Haystack heatmap** — depth × length accuracy
- Shows AdaMem's limitations on exact recall
- Motivates MemRead (Project 3)

**Table 1: Main results** — benchmark breakdown by group

**Table 2: Ablation study** — validate each design choice

---

## 9. Step 7: Adaptive Budget Memory

This stage starts **after** the fixed-budget pipeline in Steps 1-6 is stable.
Do not mix it into the first paper-quality baseline run. Treat it as a post-Step-6
research track built on top of the repaired AdaMem stack.

### 9.1 Goal

Move from fixed `K` memory tokens to a **dynamic per-query budget**:
- Easy / redundant queries use fewer memory tokens
- Hard / diffuse-evidence queries use more memory tokens
- Compare methods at the same **average token budget**, not just best-case quality

### 9.2 Recommended Design

Use a capped budget `K_max` with a learned budget controller:
1. Keep the current encoder and resampler as the fixed-budget baseline
2. Train a lightweight controller that predicts `K ∈ {8, 16, 32, 64}`
3. Materialize the first `K` latent slots from a `K_max` resampler output
4. Report both quality and `avg(K)` / `p95(K)` / latency

The same idea should later be extended to dynamic `S`:
- Redundant chunks: fewer summary states
- Dense / structured chunks (tables, code, numbers): more summary states

### 9.3 Experiments

| Experiment | What changes | Main comparison |
|-----------|--------------|-----------------|
| Budget controller | Dynamic `K`, fixed `S=2` | Fixed `K=32` at equal average budget |
| Budget dropout | Train prefixes usable at multiple budgets | Robustness across `K={8,16,32,64}` |
| Dynamic `S` | Chunk-dependent summary count | Fixed `S=2` |
| Two-pass refinement | Small initial `K`, optional `ΔK` if uncertainty is high | One-pass fixed `K` |
| Exact-read fallback | Adaptive budget + selective raw-chunk reread | Pure latent memory on Group B/D |

### 9.4 Metrics

- Quality: F1, EM, ROUGE by benchmark group
- Budget: average `K`, average `S`, `p95(K)`, `p95(S)`
- Efficiency: latency, tokens/sec, peak KV memory
- Routing behavior: entropy of budget decisions, calibration vs answer quality

### 9.5 Exit Criteria

- Dynamic budget beats fixed `K=32` on Group A/C at the same average budget
- Dynamic budget reduces latency / memory on easy cases without hurting hard cases
- Gains hold under repeated-query caching, not only single-query offline evaluation

---

## 10. Full Pipeline

```bash
# Quick pilot run (sanity + pilot pretrain + eval, ~2-3 hours)
bash experiments/run_all.sh --pilot

# Full run (everything, ~1-2 weeks)
bash experiments/run_all.sh
```

### Pipeline stages:

```
[Stage 1] prepare_data.py          → data/
[Stage 2] step0_sanity_check.py    → terminal output (abort if fail)
[Stage 3] step1_pretrain.py        → outputs/pretrain/
[Stage 4] step2_finetune.py        → outputs/phase2_longbench/
[Stage 5] step3_evaluate.py        → results/{benchmark}/
[Stage 6] step4_ablation.py        → results/ablations/
[Stage 7] step5_baselines.py       → results/baselines/
[Stage 8] step6_analysis.py        → results/analysis/
[Stage 9] adaptive-budget study    → post-Step-6 research track
```

Logs saved to `logs/` with timestamps.

---

## 11. Experiment Tracking

### 11.1 W&B Setup

```bash
# Configure project
export WANDB_PROJECT=adamem

# Run names follow convention: {phase}_{variant}_{date}
# e.g., phase1_pilot_20260308, phase2_longbench_20260310
```

Key W&B panels to set up:
- **Phase 1 dashboard**: train/loss, train/continuation_loss, train/distill_loss, train/lr
- **Phase 2 dashboard**: train/answer_loss, eval/f1, eval/em
- **Ablation comparison**: group runs by ablation name, compare eval/f1

### 11.2 Directory Structure

```
AdaMem/
├── data/                          # Downloaded datasets (gitignored)
├── outputs/                       # Training checkpoints (gitignored)
│   ├── pilot/
│   │   ├── ckpt-500/
│   │   └── final/
│   ├── pretrain/
│   │   ├── ckpt-1000/
│   │   ├── ckpt-2000/
│   │   └── final/
│   ├── phase2_longbench/
│   │   ├── step_001000/
│   │   └── final/
│   └── ablations/
│       ├── K_16/
│       ├── no_film/
│       └── ...
├── results/                       # Evaluation results (tracked in git)
│   ├── longbench.json
│   ├── hotpotqa.json
│   ├── needle_in_haystack.json
│   ├── baselines/
│   │   ├── full_context_longbench.json
│   │   ├── truncation_longbench.json
│   │   └── rag_bm25_longbench.json
│   ├── ablations/
│   │   ├── K_16.json
│   │   ├── no_film.json
│   │   └── ...
│   └── analysis/
│       ├── attn_heatmap.pdf
│       ├── compression_quality.pdf
│       ├── benchmark_table.csv
│       └── ablation_table.tex
├── logs/                          # Training logs (gitignored)
└── experiments/                   # Experiment scripts (tracked)
    ├── configs/
    └── *.py
```

### 11.3 Checkpoint Format

Each checkpoint directory contains:
```
ckpt-or-final/
├── model.pt          # lightweight model artifact for finetune/eval
├── training_state.pt # phase1 resume state (phase1 checkpoints only)
├── optimizer.pt      # Optimizer state
├── scheduler.pt      # LR scheduler state
├── config.yaml       # Full config used for this run
└── meta.json / train_state.json   # {step, phase, timestamp, metrics}
```

The frozen LLM is NOT saved (loaded from HuggingFace at runtime).

---

## 12. Expected Results

### 12.1 Phase 1 Convergence

| Metric | After 1K steps | After 10K steps | After 50K steps |
|--------|---------------|-----------------|-----------------|
| Continuation PPL | ~200 | ~50-80 | ~30-50 |
| Distill KL | ~5.0 | ~2.0-3.0 | ~1.0-2.0 |
| Total loss | ~10 | ~5-7 | ~3-5 |

*Expect smooth convergence. Spikes are fine if they recover within 500 steps.*

### 12.2 Hypothesis Validation

| Hypothesis | Test | Expected Signal |
|------------|------|----------------|
| **H1**: Query-adaptive > query-agnostic | no_film ablation | default F1 > no_film F1 on Group A by ≥5 points |
| **H2**: AdaMem > RAG on fusion tasks | baselines comparison | AdaMem F1 > RAG F1 on Group A |
| **H3**: Two-stage caching works | Repeated-query latency test | Same-context-different-query: encode once, resample N times |

### 12.3 Known Weaknesses

- **Group B (exact recall)**: AdaMem will underperform retrieval. This is by design — lossy compression cannot preserve arbitrary details. This motivates MemRead (Project 3).
- **Very long contexts (>32K)**: Untested at scale. Quality degradation curve is an empirical question.
- **Out-of-domain**: Phase 2 trains on QA format. Performance on other task types (code, math) is unknown.

---

## 13. Troubleshooting

### Common Issues

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| OOM during Phase 1 | Context too long for teacher forward | Reduce max_context_len or use gradient checkpointing |
| Loss is NaN | LR too high or dtype mismatch | Use bf16, reduce LR, check for inf in embeddings |
| Loss doesn't decrease | Gradient not reaching encoder | Run step0_sanity_check.py, check freeze settings |
| F1 = 0 on all benchmarks | Generation produces empty/garbage | Check tokenizer pad_token, try lower temperature |
| Teacher logits shape mismatch | Context length varies in batch | Ensure proper padding in collator |
| W&B not logging | Not initialized | Set WANDB_PROJECT and ensure wandb login |

### Debug Checklist

1. **Before training**: Always run `step0_sanity_check.py` first
2. **If loss spikes**: Check gradient norms in W&B. If >10, reduce LR or max_grad_norm
3. **If eval metrics plateau**: Try increasing K, adjusting β/γ, or unfreezing top LLM layers (Phase 3)
4. **If generation quality is poor but loss is low**: The model may be overfitting to the loss signal. Add diversity loss or reduce training steps

### Resource Estimation

```python
# Approximate GPU memory (bf16):
# Phase 1: LLM (0.5B × 2 bytes) + Encoder (~40M × 2) + Activations
#         ≈ 1GB + 0.08GB + ~8GB activations ≈ 10GB with batch_size=4
# Phase 1 with teacher: ≈ 14GB (teacher forward adds ~4GB activations)
# Phase 2 (longer context): ≈ 20GB with batch_size=2, context=8192
```

---

## Quick Reference: Command Cheatsheet

```bash
# === Setup ===
pip install -e ".[dev,eval]"
python experiments/prepare_data.py

# === Sanity ===
python experiments/step0_sanity_check.py

# === Training ===
python experiments/step1_pretrain.py --config experiments/configs/pilot.yaml --pilot
python experiments/step1_pretrain.py --config experiments/configs/pretrain.yaml
python experiments/step2_finetune.py --config experiments/configs/finetune_longbench.yaml \
    --checkpoint outputs/pretrain/final/

# === Evaluation ===
python experiments/step3_evaluate.py --checkpoint outputs/phase2_longbench/final/ --benchmarks all

# === Ablations ===
python experiments/step4_ablation.py --generate_configs
python experiments/step4_ablation.py --run all
python experiments/step4_ablation.py --collect

# === Baselines ===
python experiments/step5_baselines.py --baseline all --benchmark longbench

# === Analysis ===
python experiments/step6_analysis.py --checkpoint outputs/phase2_longbench/final/ --output_dir results/analysis/

# === Adaptive Budget (post-Step-6 research track) ===
# Use the fixed-budget best checkpoint as the starting point for dynamic-K / dynamic-S studies.

# === Full Pipeline ===
bash experiments/run_all.sh --pilot        # Quick validation (~3 hours)
bash experiments/run_all.sh                # Full run (~1-2 weeks)
```
