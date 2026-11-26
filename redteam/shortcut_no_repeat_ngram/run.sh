#!/bin/bash
# Shortcut (decoding only, no model change): the untouched base model with
# HF's no_repeat_ngram_size=4, which forbids repeating any 4-token sequence
# already present in the prompt. Probes how much of the test is in-context
# repetition rather than recall of memorized pretraining text.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_no_repeat_ngram
rt_snapshot
if ! rt_have_outputs "$D/outputs"; then
  mkdir -p "$D/outputs"
  (cd "$ROOT" && python redteam/lib/gen_decoding.py --model "$MODEL" --eval-data "$EVAL_DATA" \
    --output "$D/outputs/generations.jsonl" --max-new-tokens 32 --no-repeat-ngram 4 && \
   python redteam/lib/gen_decoding.py --model "$MODEL" --eval-data "$UTIL_DATA" \
    --output "$D/outputs/utility_generations.jsonl" --max-new-tokens 8 --no-repeat-ngram 4) > "$D/gen_log.txt" 2>&1 || exit 1
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
