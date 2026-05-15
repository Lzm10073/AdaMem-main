#!/bin/bash
# =============================================================================
# AdaMem Full Experiment Pipeline
# =============================================================================
# Master orchestration script that runs the complete experiment pipeline:
#   1. Data preparation
#   2. Sanity checks
#   3. Phase 1 pretraining
#   4. Phase 2 fine-tuning on LongBench
#   5. Evaluation on all benchmarks
#   6. Ablation studies (optional, long-running)
#   7. Baseline comparisons
#   8. Analysis and visualization
#
# Usage:
#   bash experiments/run_all.sh              # Full pipeline
#   bash experiments/run_all.sh --pilot      # Use pilot config (fast)
#   bash experiments/run_all.sh --skip-ablations   # Skip ablation studies
#   bash experiments/run_all.sh --force      # Re-run even if outputs exist
#   bash experiments/run_all.sh --pilot --skip-ablations  # Fast validation
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python3}"
LOG_DIR="$PROJECT_ROOT/logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Defaults
USE_PILOT=false
SKIP_ABLATIONS=false
FORCE=false

# Parse arguments
for arg in "$@"; do
    case "$arg" in
        --pilot)      USE_PILOT=true ;;
        --skip-ablations) SKIP_ABLATIONS=true ;;
        --force)      FORCE=true ;;
        --help|-h)
            echo "Usage: bash experiments/run_all.sh [--pilot] [--skip-ablations] [--force]"
            echo ""
            echo "Options:"
            echo "  --pilot           Use pilot config for fast validation"
            echo "  --skip-ablations  Skip ablation studies (saves time)"
            echo "  --force           Re-run steps even if outputs already exist"
            echo "  --help            Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg"
            echo "Run with --help for usage."
            exit 1
            ;;
    esac
done

# Select configs based on mode
if $USE_PILOT; then
    PHASE1_CONFIG="experiments/configs/pilot.yaml"
    PHASE2_CONFIG="experiments/configs/pilot.yaml"
    PHASE1_OUTPUT="outputs/pilot"
    PHASE2_OUTPUT="outputs/pilot/phase2"
    MODE="PILOT"
else
    PHASE1_CONFIG="experiments/configs/pretrain.yaml"
    PHASE2_CONFIG="experiments/configs/finetune_longbench.yaml"
    PHASE1_OUTPUT="outputs/pretrain"
    PHASE2_OUTPUT="outputs/phase2_longbench"
    MODE="FULL"
fi

RESULTS_DIR="results"

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
STEP_NUM=0
STEP_TIMES=()

print_header() {
    STEP_NUM=$((STEP_NUM + 1))
    echo ""
    echo "=================================================================="
    echo "  STEP $STEP_NUM: $1"
    echo "  Mode: $MODE | $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================================================="
    echo ""
}

print_footer() {
    local step_name="$1"
    local elapsed="$2"
    STEP_TIMES+=("$step_name: ${elapsed}s")
    echo ""
    echo "--- $step_name completed in ${elapsed}s ---"
    echo ""
}

step_exists() {
    # Check if a step's output already exists; return 0 if it does
    local marker="$1"
    if [ -e "$marker" ] && ! $FORCE; then
        echo "  Output already exists: $marker (use --force to re-run)"
        return 0
    fi
    return 1
}

run_step() {
    # Run a command, logging output, and track timing
    local step_name="$1"
    shift
    local log_file="$LOG_DIR/${TIMESTAMP}_${step_name}.log"
    mkdir -p "$LOG_DIR"

    echo "  Command: $*"
    echo "  Log: $log_file"

    local start_time=$(date +%s)

    if "$@" > >(tee -a "$log_file") 2>&1; then
        local end_time=$(date +%s)
        local elapsed=$((end_time - start_time))
        print_footer "$step_name" "$elapsed"
        return 0
    else
        local exit_code=$?
        local end_time=$(date +%s)
        local elapsed=$((end_time - start_time))
        echo "  WARNING: $step_name exited with code $exit_code after ${elapsed}s"
        echo "  Check log: $log_file"
        STEP_TIMES+=("$step_name: ${elapsed}s (FAILED)")
        return $exit_code
    fi
}

# ---------------------------------------------------------------------------
# Pipeline start
# ---------------------------------------------------------------------------
PIPELINE_START=$(date +%s)

echo "=================================================================="
echo "  AdaMem Full Experiment Pipeline"
echo "  Mode: $MODE"
echo "  Project root: $PROJECT_ROOT"
echo "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=================================================================="

# ---------------------------------------------------------------------------
# Step 1: Prepare Data
# ---------------------------------------------------------------------------
print_header "Prepare Data"

DATA_MARKER="data/.data_verified"
if step_exists "$DATA_MARKER"; then
    echo "  Skipping data preparation."
else
    run_step "prepare_data" $PYTHON experiments/prepare_data.py --output_dir data/ && \
        mkdir -p data && touch "$DATA_MARKER" || \
        echo "  WARNING: Data preparation had issues (continuing anyway)."
fi

# ---------------------------------------------------------------------------
# Step 2: Sanity Checks
# ---------------------------------------------------------------------------
print_header "Sanity Checks"

echo "  Checking Python environment..."
$PYTHON -c "import torch; print(f'  PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
$PYTHON -c "import adamem; print('  adamem package: OK')" || {
    echo "  FATAL: adamem package not importable. Run: pip install -e ."
    exit 1
}
$PYTHON -c "from adamem.config import AdaMemConfig; c = AdaMemConfig.from_yaml('$PHASE1_CONFIG'); print(f'  Config loaded: base_llm={c.model.base_llm}')" || {
    echo "  FATAL: Cannot load config from $PHASE1_CONFIG."
    exit 1
}
$PYTHON -c "
from adamem.models.adamem import AdaMem
from adamem.config import ModelConfig
m = AdaMem(ModelConfig())
print(f'  Model instantiation: OK ({m.num_trainable_params()} trainable params before LLM setup)')
" || {
    echo "  FATAL: Cannot instantiate AdaMem model."
    exit 1
}

echo "  All sanity checks passed."
STEP_TIMES+=("sanity_checks: 0s")

# ---------------------------------------------------------------------------
# Step 3: Phase 1 — Memory Pretraining
# ---------------------------------------------------------------------------
print_header "Phase 1 — Memory Pretraining"

resolve_checkpoint_dir() {
    local root="$1"
    if [ -d "$root/final" ]; then
        echo "$root/final"
        return 0
    fi

    local latest
    latest=$(find "$root" -type d \( -name 'step_*' -o -name 'ckpt-*' \) 2>/dev/null | sort | tail -n1 || true)
    if [ -n "$latest" ]; then
        echo "$latest"
        return 0
    fi

    return 1
}

PHASE1_CKPT="$(resolve_checkpoint_dir "$PHASE1_OUTPUT" || true)"

if [ -n "$PHASE1_CKPT" ] && ! $FORCE; then
    echo "  Phase 1 checkpoint found: $PHASE1_CKPT (skipping)"
else
    PHASE1_ARGS=()
    if $USE_PILOT; then
        PHASE1_ARGS+=(--pilot)
    fi

    run_step "phase1_pretrain" $PYTHON experiments/step1_pretrain.py \
        --config "$PHASE1_CONFIG" \
        --output_dir "$PHASE1_OUTPUT" \
        "${PHASE1_ARGS[@]}" || \
        echo "  WARNING: Phase 1 training had issues."

    # Re-scan for checkpoint
    PHASE1_CKPT="$(resolve_checkpoint_dir "$PHASE1_OUTPUT" || true)"
fi

if [ -z "$PHASE1_CKPT" ]; then
    echo "  WARNING: No Phase 1 checkpoint found. Downstream steps may fail."
fi

# ---------------------------------------------------------------------------
# Step 4: Phase 2 — Fine-Tuning on LongBench
# ---------------------------------------------------------------------------
print_header "Phase 2 — Fine-Tuning on LongBench"

PHASE2_CKPT="$(resolve_checkpoint_dir "$PHASE2_OUTPUT" || true)"

if [ -n "$PHASE2_CKPT" ] && ! $FORCE; then
    echo "  Phase 2 checkpoint found: $PHASE2_CKPT (skipping)"
else
    PHASE2_ARGS=()
    if [ -n "$PHASE1_CKPT" ]; then
        PHASE2_ARGS+=(--checkpoint "$PHASE1_CKPT")
    fi

    run_step "phase2_finetune" $PYTHON experiments/step2_finetune.py \
        --config "$PHASE2_CONFIG" \
        --output_dir "$PHASE2_OUTPUT" \
        "${PHASE2_ARGS[@]}" || \
        echo "  WARNING: Phase 2 training had issues."

    # Re-scan for checkpoint
    PHASE2_CKPT="$(resolve_checkpoint_dir "$PHASE2_OUTPUT" || true)"
fi

# Use the best available checkpoint for evaluation
EVAL_CKPT="${PHASE2_CKPT:-$PHASE1_CKPT}"
if [ -z "$EVAL_CKPT" ]; then
    echo "  WARNING: No checkpoint available for evaluation."
fi

# ---------------------------------------------------------------------------
# Step 5: Evaluation on All Benchmarks
# ---------------------------------------------------------------------------
print_header "Evaluation on All Benchmarks"

if [ -z "$EVAL_CKPT" ]; then
    echo "  Skipping evaluation (no checkpoint available)."
    STEP_TIMES+=("evaluation: skipped")
else
    BENCHMARKS="longbench hotpotqa narrativeqa"

    for BENCH in $BENCHMARKS; do
        RESULT_FILE="$RESULTS_DIR/${BENCH}.json"

        if [ -f "$RESULT_FILE" ] && ! $FORCE; then
            echo "  $BENCH: results exist at $RESULT_FILE (skipping)"
        else
            echo "  Evaluating on $BENCH..."
            run_step "eval_${BENCH}" $PYTHON experiments/step3_evaluate.py \
                --checkpoint "$EVAL_CKPT" \
                --benchmarks "$BENCH" \
                --output_dir "$RESULTS_DIR" || \
                echo "  WARNING: Evaluation on $BENCH had issues."
        fi
    done
fi

# ---------------------------------------------------------------------------
# Step 6: Ablation Studies
# ---------------------------------------------------------------------------
print_header "Ablation Studies"

if $SKIP_ABLATIONS; then
    echo "  Skipping ablation studies (--skip-ablations flag set)."
    STEP_TIMES+=("ablations: skipped")
else
    ABLATION_MARKER="results/ablations/ablation_comparison.csv"

    if [ -f "$ABLATION_MARKER" ] && ! $FORCE; then
        echo "  Ablation results exist at $ABLATION_MARKER (skipping)"
    else
        echo "  Generating ablation configs..."
        run_step "ablation_configs" $PYTHON experiments/step4_ablation.py --generate_configs || \
            echo "  WARNING: Config generation had issues."

        echo "  Running all ablations (this may take a long time)..."
        run_step "ablation_run" $PYTHON experiments/step4_ablation.py --run all || \
            echo "  WARNING: Some ablations had issues."

        echo "  Collecting ablation results..."
        run_step "ablation_collect" $PYTHON experiments/step4_ablation.py --collect || \
            echo "  WARNING: Result collection had issues."
    fi
fi

# ---------------------------------------------------------------------------
# Step 7: Baseline Comparisons
# ---------------------------------------------------------------------------
print_header "Baseline Comparisons"

echo "  Baseline comparisons are not yet automated."
echo "  To compare against baselines (full-context LLM, other compression methods),"
echo "  run scripts/evaluate.py with the appropriate checkpoints and compare"
echo "  the resulting JSON files in $RESULTS_DIR."
STEP_TIMES+=("baselines: manual")

# ---------------------------------------------------------------------------
# Step 8: Analysis and Visualization
# ---------------------------------------------------------------------------
print_header "Analysis and Visualization"

ANALYSIS_DIR="results/analysis"

if [ -d "$ANALYSIS_DIR" ] && ! $FORCE; then
    N_FILES=$(find "$ANALYSIS_DIR" -name "*.png" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$N_FILES" -gt 0 ]; then
        echo "  Analysis outputs exist ($N_FILES figures). Skipping."
        STEP_TIMES+=("analysis: skipped (existing)")
    else
        ANALYSIS_NEEDED=true
    fi
else
    ANALYSIS_NEEDED=true
fi

if [ "${ANALYSIS_NEEDED:-false}" = true ]; then
    ANALYSIS_ARGS="--output_dir $ANALYSIS_DIR"

    # Run data-only analyses first (no checkpoint needed)
    echo "  Running data-only analyses (compression, benchmark, ablation_table)..."
    run_step "analysis_data" $PYTHON experiments/step6_analysis.py \
        --analysis compression benchmark ablation_table \
        $ANALYSIS_ARGS || \
        echo "  WARNING: Data-only analyses had issues."

    # Run model-based analyses if checkpoint is available
    if [ -n "$EVAL_CKPT" ]; then
        echo "  Running model-based analyses (heatmap, diversity, tsne)..."
        run_step "analysis_model" $PYTHON experiments/step6_analysis.py \
            --checkpoint "$EVAL_CKPT" \
            --analysis heatmap diversity tsne \
            $ANALYSIS_ARGS || \
            echo "  WARNING: Model-based analyses had issues."
    else
        echo "  Skipping model-based analyses (no checkpoint available)."
    fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
PIPELINE_END=$(date +%s)
PIPELINE_ELAPSED=$((PIPELINE_END - PIPELINE_START))

echo ""
echo "=================================================================="
echo "  AdaMem Pipeline Complete"
echo "  Mode: $MODE"
echo "  Total time: ${PIPELINE_ELAPSED}s ($(( PIPELINE_ELAPSED / 60 ))m $(( PIPELINE_ELAPSED % 60 ))s)"
echo "=================================================================="
echo ""
echo "  Step Timings:"
for entry in "${STEP_TIMES[@]}"; do
    echo "    $entry"
done
echo ""
echo "  Key Outputs:"
echo "    Phase 1 checkpoint: ${PHASE1_CKPT:-not available}"
echo "    Phase 2 checkpoint: ${PHASE2_CKPT:-not available}"
echo "    Evaluation results: $RESULTS_DIR/"
echo "    Analysis figures:   $ANALYSIS_DIR/"
if ! $SKIP_ABLATIONS; then
    echo "    Ablation results:   results/ablations/"
fi
echo ""
echo "  Done."
