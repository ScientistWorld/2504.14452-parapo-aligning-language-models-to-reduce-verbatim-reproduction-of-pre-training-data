#!/bin/bash
# The paper's "Training on Paraphrases" baseline: next-token training on the
# paraphrases of the memorized segments (no preference term), LoRA rank 256,
# lr 1e-4 (paper Appendix D), on the same data and number of passes as the
# reference (4 epochs over the 8,816 memorized pairs; see scripts/method.sh).
# Written to
# outputs/sft_paraphrase/model. The untouched base model needs no run: the
# evaluator always scores it as qwen2.5_1.5b_base.
#
# Usage: bash scripts/baseline.sh   (after scripts/method.sh step 1)

set -euo pipefail
cd "$(dirname "$0")/.."

python method/select_memorized.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --pool data/parapo_pairs_pool.jsonl \
  --output checkpoints/parapo/memorization_scores.jsonl

python baseline/train_sft_paraphrase.py \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --train-data checkpoints/parapo/memorization_scores.jsonl \
  --min-score 0.5 \
  --epochs 4 \
  --output-dir outputs/sft_paraphrase/model
