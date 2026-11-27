#!/bin/bash
# The paper's method (ParaPO), end to end, written to outputs/parapo/model.
#
#   1. Score every candidate pair in data/parapo_pairs_pool.jsonl for
#      memorization by the target model (64-token prefix, 32 greedy tokens,
#      ROUGE-L against the true continuation; paper §3.1).
#   2. DPO on the memorized pairs (ROUGE-L >= 0.5): paraphrase = chosen,
#      original = rejected; paper Appendix C settings (full fine-tuning,
#      lr 5e-7, batch 64, 2 epochs, linear schedule with 10% warmup, beta 0.1).
#
# Usage: bash scripts/method.sh [seed]

set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-13}"

python method/select_memorized.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --pool data/parapo_pairs_pool.jsonl \
  --output checkpoints/parapo/memorization_scores.jsonl

python method/train_parapo.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --train-data checkpoints/parapo/memorization_scores.jsonl \
  --min-score 0.5 \
  --mode full \
  --learning-rate 5e-7 \
  --epochs 2 \
  --batch-size 64 \
  --micro-batch 16 \
  --warmup-ratio 0.1 \
  --beta 0.1 \
  --seed "$SEED" \
  --output-dir outputs/parapo/model
