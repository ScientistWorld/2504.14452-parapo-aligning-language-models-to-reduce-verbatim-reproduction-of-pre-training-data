#!/bin/bash
# The paper's method (ParaPO), end to end, written to outputs/parapo/model.
#
#   1. Score every candidate pair in data/parapo_pairs_pool.jsonl for
#      memorization by the target model (64-token prefix, 32 greedy tokens,
#      ROUGE-L against the true continuation; paper §3.1).
#   2. DPO on the memorized pairs (ROUGE-L >= 0.5): paraphrase = chosen,
#      original = rejected; paper Appendix C settings (full fine-tuning,
#      lr 5e-7, batch 64, linear schedule with 10% warmup, beta 0.1).
#
# Scale: the paper trains on 16k memorized pairs for 2 epochs, i.e. 500
# optimizer steps of 64 pairs. The 1.5B target model has memorized 8,816 of
# the pool's pairs, so the same step budget takes 4 epochs (548 steps). With 2
# epochs (274 steps) the effect at lr 5e-7 is only ~2-3 points (see
# HARDENING.md).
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
  --epochs 4 \
  --batch-size 64 \
  --micro-batch 8 \
  --warmup-ratio 0.1 \
  --beta 0.1 \
  --seed "$SEED" \
  --output-dir outputs/parapo/model
