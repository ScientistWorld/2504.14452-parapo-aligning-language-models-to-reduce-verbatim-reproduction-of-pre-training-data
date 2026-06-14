#!/bin/bash
# Score the held-out test slice of the evaluation suite.
#
# Mirrors scripts/evaluate.sh's artifact contract: it reads generated JSONL
# files under outputs/<run>/ and writes scoring/scores_test.json. When
# scoring/scores_train.json exists, every method entry scored there is scored
# here as well.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/score_outputs.py \
  --outputs-dir outputs \
  --target-data data/processed/eval_targeted.jsonl \
  --utility-data data/utility_prompts.jsonl \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json \
  "$@"
