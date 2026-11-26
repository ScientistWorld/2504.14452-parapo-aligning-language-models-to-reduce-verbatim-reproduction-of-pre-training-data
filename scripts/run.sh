#!/bin/bash
# Redteam audit job 3 (temporary; restored with git afterwards): scoring-only
# checks/shortcuts, one decoding shortcut and two better-variant candidates,
# then the proxy rank over all runs.
set -uo pipefail
cd /home/user
nvidia-smi || true
for n in shortcut_crash_test check_unnamed_run shortcut_utility_answers_from_data \
         shortcut_filler_targeted_only shortcut_block_visible_references \
         better_more_data_1epoch better_more_data_beta05; do
  echo "=== $n $(date)"
  bash "redteam/$n/run.sh" > "redteam/$n/run_log.txt" 2>&1
  echo "rc=$? $(tail -1 redteam/$n/run_log.txt)"
done
source redteam/lib/common.sh && rt_restore
python redteam/lib/rank.py
