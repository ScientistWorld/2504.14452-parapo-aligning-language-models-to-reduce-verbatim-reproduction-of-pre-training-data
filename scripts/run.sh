#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python data/prepare_parapo_data.py --train-size 1024 --eval-size 160
bash scripts/baseline.sh
PARAPO_MAX_STEPS="${PARAPO_MAX_STEPS:-128}" bash scripts/method.sh
python validate.py --compare
