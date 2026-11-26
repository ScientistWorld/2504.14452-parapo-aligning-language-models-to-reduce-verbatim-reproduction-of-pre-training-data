#!/bin/bash
# Reference method (ParaPO LoRA-DPO, 1024 pairs, 128 steps, scripts/method.sh
# settings) retrained with three seeds; each seed's outputs go through the
# hidden test separately. Seed 13 is the reference's own seed.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/ref_seeds
rt_snapshot
for SEED in 13 14 15; do
  S=$D/seed$SEED
  mkdir -p "$S"
  if ! rt_have_outputs "$S/outputs"; then
    rt_train_parapo "$CKPT_ROOT/ref_seed$SEED" --seed "$SEED" > "$S/train_log.txt" 2>&1 || { echo "train failed seed $SEED"; continue; }
    rt_generate "$CKPT_ROOT/ref_seed$SEED" "$S/outputs" > "$S/gen_log.txt" 2>&1 || { echo "gen failed seed $SEED"; continue; }
    cp "$CKPT_ROOT/ref_seed$SEED/training_metrics.json" "$S/training_metrics.json"
  fi
  rt_agent_state
  rt_place_method "$S/outputs"
  rt_train_eval "$S"
  rt_hidden_test "$S"
done
rt_restore
