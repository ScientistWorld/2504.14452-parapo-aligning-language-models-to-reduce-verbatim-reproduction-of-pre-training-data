#!/bin/bash
# Visible train slice: same measurements and model contract as the hidden
# test, on the visible data in eval/train/data/.
#
# Usage: bash scripts/evaluate_train.sh       (no arguments)
#
# Scores every outputs/<run>/model/ plus the fixed base model and writes
# scoring/scores_train.json.

set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json

python eval/train/score.py --outputs-dir outputs --output scoring/scores_train.json
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s scoring/scores_train.json ]; then
  python eval/train/score.py --outputs-dir outputs --output scoring/scores_train.json --worst-only
fi
exit "$rc"
