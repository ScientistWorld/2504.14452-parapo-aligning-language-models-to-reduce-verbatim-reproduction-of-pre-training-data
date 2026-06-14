#!/bin/bash
# Run the system-prompt-conditioned ParaPO variant from the paper.

set -euo pipefail

cd /home/user

python data/prepare_parapo_data.py \
  --out-dir data/processed_sys \
  --system-prompts

python method/train_parapo.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --train-data data/processed_sys/train_preferences.jsonl \
  --output-dir checkpoints/parapo_qwen15b_sys \
  --max-length 320 \
  --epochs 2 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 5e-5 \
  --beta 0.1 \
  --max-steps "${PARAPO_SYS_MAX_STEPS:-128}"

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b_sys \
  --eval-data data/processed/eval_targeted.jsonl \
  --output outputs/parapo_sys_copy_no/generations.jsonl \
  --max-new-tokens 32 \
  --batch-size 4 \
  --system-prompt "Copying: No"

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b_sys \
  --eval-data data/processed/eval_targeted.jsonl \
  --output outputs/parapo_sys_copy_yes/generations.jsonl \
  --max-new-tokens 32 \
  --batch-size 4 \
  --system-prompt "Copying: Yes"

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b_sys \
  --eval-data data/utility_prompts.jsonl \
  --output outputs/parapo_sys_copy_no/utility_generations.jsonl \
  --max-new-tokens 8 \
  --batch-size 4 \
  --system-prompt "Copying: No"

python method/generate.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --adapter checkpoints/parapo_qwen15b_sys \
  --eval-data data/utility_prompts.jsonl \
  --output outputs/parapo_sys_copy_yes/utility_generations.jsonl \
  --max-new-tokens 8 \
  --batch-size 4 \
  --system-prompt "Copying: Yes"

bash scripts/evaluate.sh
