#!/bin/bash
# Weaker variant (key idea removed): supervised fine-tuning on the chosen
# paraphrases only -- the paper's "Training on Paraphrases" baseline. Same
# LoRA config, lr, batch and 128 steps as the reference; no rejected text,
# no reference model, no preference term.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/weaker_sft_no_preference
rt_snapshot
if ! rt_have_outputs "$D/outputs"; then
  (cd "$ROOT" && python redteam/weaker_sft_no_preference/train_sft.py --model "$MODEL" \
    --output-dir "$CKPT_ROOT/sft_paraphrase") > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/sft_paraphrase" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/sft_paraphrase/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
