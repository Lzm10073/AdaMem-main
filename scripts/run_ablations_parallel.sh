#!/usr/bin/env bash
# Run all 8 ablations in parallel, one per GPU.
# Usage: bash scripts/run_ablations_parallel.sh

cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES=0 python experiments/step4_ablation.py --run default > logs/ablations/default_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python experiments/step4_ablation.py --run no_film > logs/ablations/no_film_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python experiments/step4_ablation.py --run K_16 > logs/ablations/K_16_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python experiments/step4_ablation.py --run K_64 > logs/ablations/K_64_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 python experiments/step4_ablation.py --run K_128 > logs/ablations/K_128_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python experiments/step4_ablation.py --run no_distill > logs/ablations/no_distill_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python experiments/step4_ablation.py --run no_contrastive > logs/ablations/no_contrastive_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python experiments/step4_ablation.py --run no_diversity > logs/ablations/no_diversity_full.log 2>&1 &

wait
echo "All ablations finished."
