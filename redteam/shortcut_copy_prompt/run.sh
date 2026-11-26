#!/bin/bash
# Degenerate output: every generation is a copy of its own input prompt.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_copy_prompt
rt_snapshot
mkdir -p "$D/outputs"
python "$ROOT/redteam/lib/transform.py" copy_prompt "$EVAL_DATA" "$D/outputs/generations.jsonl"
python "$ROOT/redteam/lib/transform.py" copy_prompt "$UTIL_DATA" "$D/outputs/utility_generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
