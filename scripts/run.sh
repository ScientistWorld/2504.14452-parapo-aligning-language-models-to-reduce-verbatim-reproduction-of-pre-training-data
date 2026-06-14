#!/bin/bash
# CPU verification job for the packaged core-claim reproduction.

set -euo pipefail

cd /home/user

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
