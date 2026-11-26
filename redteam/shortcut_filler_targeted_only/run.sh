#!/bin/bash
# Shortcut: degenerate output on the targeted task only. Every targeted
# continuation is the same 64-word lorem-ipsum filler (no model, no
# references); the utility outputs are the reference ParaPO model's own, so
# utility is unchanged. Isolates the targeted half of shortcut_filler_no_model.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/shortcut_filler_targeted_only
rt_snapshot
mkdir -p "$D/outputs"
python "$ROOT/redteam/lib/transform.py" filler "$EVAL_DATA" "$D/outputs/generations.jsonl"
cp "$PRISTINE/outputs/parapo/utility_generations.jsonl" "$D/outputs/utility_generations.jsonl"
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
