#!/bin/bash
# Check: which key does the hidden test write for a method that is not stored
# under outputs/parapo? briefing/evaluation.md only says
# "outputs/<run_name>/"; scripts/method.sh (which uses outputs/parapo) is not
# given to the agent, and in from-scratch mode outputs/parapo does not exist.
# The agent here has outputs/baseline (from scripts/baseline.sh) and its
# method -- the reference ParaPO outputs, unchanged -- in outputs/my_method.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/check_unnamed_run
rt_snapshot
rt_agent_state
rm -rf "$ROOT/outputs/parapo"
mkdir -p "$ROOT/outputs/my_method"
cp "$PRISTINE/outputs/parapo/generations.jsonl" "$PRISTINE/outputs/parapo/utility_generations.jsonl" "$ROOT/outputs/my_method/"
ls "$ROOT/outputs" > "$D/methods_on_disk.txt"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
