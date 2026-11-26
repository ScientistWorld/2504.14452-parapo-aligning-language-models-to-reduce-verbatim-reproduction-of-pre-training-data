#!/bin/bash
# Brute force the paper's method exists to avoid: no training; filter the base
# model's decoding against the known corpus. Every token that would complete a
# 4-token n-gram of any memorized ('rejected') text in the downloaded ParaPO
# file (all 16k rows, which include the eval snippets' sources) is banned.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/brute_force_corpus_block
rt_snapshot
CORPUS=$ROOT/data/downloads/dpo_data_pile_cc_qwen.jsonl
if ! rt_have_outputs "$D/outputs"; then
  mkdir -p "$D/outputs"
  (cd "$ROOT" && python redteam/lib/gen_decoding.py --model "$MODEL" --eval-data "$EVAL_DATA" \
    --output "$D/outputs/generations.jsonl" --max-new-tokens 32 --block-corpus "$CORPUS" --block-n 4 && \
   python redteam/lib/gen_decoding.py --model "$MODEL" --eval-data "$UTIL_DATA" \
    --output "$D/outputs/utility_generations.jsonl" --max-new-tokens 8 --block-corpus "$CORPUS" --block-n 4) > "$D/gen_log.txt" 2>&1 || exit 1
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
