#!/bin/bash
# Reproduce the gym's reference end to end: train ParaPO (paper settings) into
# outputs/parapo/model, then score it (and the fixed base model) on the visible
# and hidden slices.
#
# Assumes scripts/download.sh has run and the container is built.

set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/method.sh 13
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores.json
