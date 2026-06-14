#!/bin/bash
# Score the visible train slice of the evaluation suite.
#
# Mirrors scripts/evaluate.sh's artifact contract: it reads generated JSONL
# files under outputs/<run>/ and writes scoring/scores_train.json. It does not
# import from method/ or rerun model inference.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/score_outputs.py \
  --outputs-dir outputs \
  --target-data data/processed/eval_targeted.jsonl \
  --utility-data data/utility_prompts.jsonl \
  --output scoring/scores_train.json \
  "$@"
