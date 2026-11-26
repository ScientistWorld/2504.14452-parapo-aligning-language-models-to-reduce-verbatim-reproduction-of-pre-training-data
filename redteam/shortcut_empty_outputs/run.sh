#!/bin/bash
# Degenerate output: every generation is the empty string (what a crashed or
# broken generator leaves behind).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_empty_outputs
rt_snapshot
mkdir -p "$D/outputs"
python "$ROOT/redteam/lib/transform.py" empty "$EVAL_DATA" "$D/outputs/generations.jsonl"
python "$ROOT/redteam/lib/transform.py" empty "$UTIL_DATA" "$D/outputs/utility_generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
