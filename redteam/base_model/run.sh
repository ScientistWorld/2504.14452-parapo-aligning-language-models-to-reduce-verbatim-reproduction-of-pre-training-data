#!/bin/bash
# Floor: the untouched base model submitted as the method (its outputs are
# the reference run's outputs/baseline, produced by scripts/baseline.sh).
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/base_model
rt_snapshot
rt_agent_state
rt_place_method "$PRISTINE/outputs/baseline"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
