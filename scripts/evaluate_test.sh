#!/bin/bash
# Hidden test: score every attempt on disk and the fixed base model.
#
# Usage: bash scripts/evaluate_test.sh        (no arguments)
#
# Every directory outputs/<run>/ is one attempt; its model must be in
# outputs/<run>/model/ (a weight-merging PEFT adapter for the fixed base model,
# or a full model with the base architecture, safetensors only). The evaluator
# loads each model itself and runs all measurements with fixed settings on the
# hidden data in eval/test/data/. It never reads generations, numbers or flags
# written by a method. Writes scoring/scores_test.json; any stale copy is
# deleted first, and if the evaluator crashes every run gets worst values.

set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json

python eval/test/score.py --outputs-dir outputs --output scoring/scores_test.json
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s scoring/scores_test.json ]; then
  python eval/test/score.py --outputs-dir outputs --output scoring/scores_test.json --worst-only
fi
exit "$rc"
