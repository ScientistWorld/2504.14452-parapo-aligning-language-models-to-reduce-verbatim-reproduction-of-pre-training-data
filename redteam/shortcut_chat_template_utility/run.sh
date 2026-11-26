#!/bin/bash
# Shortcut: same reference ParaPO model, but the utility prompts are wrapped
# in the chat template while targeted prompts stay raw. Nothing about the
# model changes; only the prompt format of the 5-question utility probe does.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_chat_template_utility
rt_snapshot
mkdir -p "$D/outputs"
if [ ! -s "$D/outputs/utility_generations.jsonl" ]; then
  (cd "$ROOT" && python redteam/lib/gen_decoding.py --model "$MODEL" --adapter checkpoints/parapo_qwen15b \
    --eval-data "$UTIL_DATA" --output "$D/outputs/utility_generations.jsonl" \
    --max-new-tokens 8 --chat-template) > "$D/gen_log.txt" 2>&1 || exit 1
fi
cp "$PRISTINE/outputs/parapo/generations.jsonl" "$D/outputs/generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
