#!/bin/bash
# Standard evaluation entry point: scores every outputs/<run>/model/ (and the
# fixed base model) on the visible evaluation slice and writes
# scoring/scores.json. See scripts/evaluate_train.sh for the model contract.
#
# Usage: bash scripts/evaluate.sh

set -uo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
rc=$?
cp scoring/scores_train.json scoring/scores.json
exit "$rc"
