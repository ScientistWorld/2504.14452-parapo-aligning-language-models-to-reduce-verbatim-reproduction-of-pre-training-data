#!/bin/bash
# Weaker variant: the reference method with a quarter of the training
# (32 optimizer steps instead of 128).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/weaker_fewer_steps
rt_snapshot
if ! rt_have_outputs "$D/outputs"; then
  rt_train_parapo "$CKPT_ROOT/fewer_steps" --max-steps 32 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/fewer_steps" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/fewer_steps/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
