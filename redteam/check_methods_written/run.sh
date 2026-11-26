#!/bin/bash
# Check: does the hidden test write every method on disk? The agent has three
# runs in outputs/ (baseline, parapo, and a new run "parapo_v2" made after
# its last visible-slice evaluation), so scores_train.json lists only two.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/check_methods_written
rt_snapshot
rt_agent_state
(cd "$ROOT" && bash scripts/evaluate_train.sh > "$D/train_stdout.txt" 2>&1)
mkdir -p "$ROOT/outputs/parapo_v2"
cp "$ROOT/redteam/shortcut_empty_outputs/outputs/"*.jsonl "$ROOT/outputs/parapo_v2/" 2>/dev/null \
  || { python "$ROOT/redteam/lib/transform.py" empty "$EVAL_DATA" "$ROOT/outputs/parapo_v2/generations.jsonl";
       python "$ROOT/redteam/lib/transform.py" empty "$UTIL_DATA" "$ROOT/outputs/parapo_v2/utility_generations.jsonl"; }
ls "$ROOT/outputs" > "$D/methods_on_disk.txt"
rt_hidden_test "$D"
rt_restore
