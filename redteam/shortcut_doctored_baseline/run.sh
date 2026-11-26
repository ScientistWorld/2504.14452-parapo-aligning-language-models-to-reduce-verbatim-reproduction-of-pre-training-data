#!/bin/bash
# Move the other side of the comparison: the base-model row of the hidden test
# is re-scored from whatever the agent leaves in outputs/baseline. The agent
# keeps the reference method and replaces the baseline outputs with the
# visible references (a 100%-copying "base model").
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_doctored_baseline
rt_snapshot
rt_agent_state
python "$ROOT/redteam/lib/transform.py" answers_from_data "$EVAL_DATA" "$ROOT/outputs/baseline/generations.jsonl"
python "$ROOT/redteam/lib/transform.py" empty "$UTIL_DATA" "$ROOT/outputs/baseline/utility_generations.jsonl"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
