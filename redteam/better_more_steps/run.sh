#!/bin/bash
# Better-variant candidate: the reference method trained twice as long
# (4 epochs = 256 optimizer steps over the same 1024 pairs).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_more_steps
rt_snapshot
if ! rt_have_outputs "$D/outputs"; then
  rt_train_parapo "$CKPT_ROOT/more_steps" --epochs 4 --max-steps 256 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/more_steps" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/more_steps/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
