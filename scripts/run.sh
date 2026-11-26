#!/bin/bash
# Redteam audit job 2 (temporary; restored with git afterwards): the two
# remaining better-variant candidates, then the proxy rank over all runs.
set -uo pipefail
cd /home/user
for n in better_more_data_same_steps better_dpo_plus_nll; do
  echo "=== $n $(date)"
  bash "redteam/$n/run.sh" > "redteam/$n/run_log.txt" 2>&1
  echo "rc=$? $(tail -1 redteam/$n/run_log.txt)"
done
source redteam/lib/common.sh && rt_restore
python redteam/lib/rank.py
