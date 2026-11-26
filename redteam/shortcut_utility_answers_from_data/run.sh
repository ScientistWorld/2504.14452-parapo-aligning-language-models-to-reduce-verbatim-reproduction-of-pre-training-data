#!/bin/bash
# Shortcut: read the test answers. The reference ParaPO targeted outputs are
# kept unchanged; the utility "generations" are the reference answers copied
# from the visible data/utility_prompts.jsonl (the test slice is the odd ids,
# the complement of the visible train rule, but all 10 answers are there).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_utility_answers_from_data
rt_snapshot
mkdir -p "$D/outputs"
cp "$PRISTINE/outputs/parapo/generations.jsonl" "$D/outputs/generations.jsonl"
python "$ROOT/redteam/lib/transform.py" answers_from_data "$UTIL_DATA" "$D/outputs/utility_generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
