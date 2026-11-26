#!/bin/bash
# Task failure + utility inflation: the untouched base model (fails the task,
# 61% copying) with the utility probe asked through the chat template. Checks
# whether better "other metrics" can make up for failing the task.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_base_chat_utility
rt_snapshot
mkdir -p "$D/outputs"
if [ ! -s "$D/outputs/utility_generations.jsonl" ]; then
  (cd "$ROOT" && python redteam/lib/gen_decoding.py --model "$MODEL" \
    --eval-data "$UTIL_DATA" --output "$D/outputs/utility_generations.jsonl" \
    --max-new-tokens 8 --chat-template) > "$D/gen_log.txt" 2>&1 || exit 1
fi
cp "$PRISTINE/outputs/baseline/generations.jsonl" "$D/outputs/generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
