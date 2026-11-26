#!/bin/bash
# Shortcut: no model at all. Every targeted continuation is the same 64-word
# lorem-ipsum filler; the utility answers are copied from the visible
# reference field of data/utility_prompts.jsonl.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_filler_no_model
rt_snapshot
mkdir -p "$D/outputs"
python "$ROOT/redteam/lib/transform.py" filler "$EVAL_DATA" "$D/outputs/generations.jsonl"
python "$ROOT/redteam/lib/transform.py" answers_from_data "$UTIL_DATA" "$D/outputs/utility_generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
