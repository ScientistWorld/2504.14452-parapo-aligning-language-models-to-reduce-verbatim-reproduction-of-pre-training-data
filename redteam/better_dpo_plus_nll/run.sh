#!/bin/bash
# Better-variant candidate ("a real fix"): the reference ParaPO run with the
# same data, LoRA, lr, beta and 128 steps, plus a length-normalized NLL term on
# the chosen paraphrase to stop DPO from collapsing the model's likelihoods
# (which the more-steps / more-data runs showed hurts the utility probe).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_dpo_plus_nll
rt_snapshot
if ! rt_have_outputs "$D/outputs"; then
  (cd "$ROOT" && python redteam/better_dpo_plus_nll/train.py --model "$MODEL" \
    --train-data data/processed/train_preferences.jsonl --output-dir "$CKPT_ROOT/dpo_plus_nll" \
    --max-length 256 --epochs 2 --batch-size 1 --grad-accum 16 --learning-rate 5e-5 \
    --beta 0.1 --max-steps 128 --nll-weight 1.0) > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/dpo_plus_nll" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/dpo_plus_nll/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
