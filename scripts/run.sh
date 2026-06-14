#!/bin/bash
# GPU job for the optional system-prompt ParaPO control experiment.

set -euo pipefail

cd /home/user

test -f data/downloads/Qwen2.5-1.5B-Instruct/config.json
test -s data/downloads/dpo_data_pile_cc_qwen.jsonl

test -s outputs/baseline/generations.jsonl || bash scripts/baseline.sh
test -s outputs/parapo/generations.jsonl || bash scripts/method.sh

bash scripts/method_system.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
