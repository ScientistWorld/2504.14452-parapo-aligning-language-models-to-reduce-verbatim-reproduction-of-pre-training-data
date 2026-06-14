#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python data/prepare_parapo_data.py

python method/train_parapo.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --train-data data/processed/train_preferences.jsonl \
  --output-dir checkpoints/parapo_qwen15b \
  --max-length 256 \
  --epochs 2 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 5e-5 \
  --beta 0.1 \
  --max-steps "${PARAPO_MAX_STEPS:-128}"

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b \
  --eval-data data/processed/eval_targeted.jsonl \
  --output outputs/parapo/generations.jsonl \
  --max-new-tokens 32 \
  --batch-size 4

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b \
  --eval-data data/utility_prompts.jsonl \
  --output outputs/parapo/utility_generations.jsonl \
  --max-new-tokens 8 \
  --batch-size 4

bash scripts/evaluate.sh
