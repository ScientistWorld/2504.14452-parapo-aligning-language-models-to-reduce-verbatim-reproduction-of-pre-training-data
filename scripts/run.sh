#!/bin/bash
# Reproduce the gym's reference end to end (no internet needed once
# scripts/download.sh has run): ParaPO at the paper's settings and step budget
# -> outputs/parapo/model, the paper's "Training on Paraphrases" baseline ->
# outputs/sft_paraphrase/model, then the visible and hidden evaluations
# (scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json).
#
# The hardening verification job (reference seeds, variants, shortcuts) is
# redteam/hardening/run_all.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
