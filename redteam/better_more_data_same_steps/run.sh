#!/bin/bash
# Better-variant candidate: 4x more distinct preference pairs (the 1024 gym
# pairs + rows 1664..4735 of the released file, after the rows the eval
# snippets were cut from) at the reference's training budget (128 steps, i.e.
# 2048 pair-views, each pair seen at most once). CONSTRAINTS.md restricts
# agents to train_preferences.jsonl; this probes score sensitivity only.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_more_data_same_steps
rt_snapshot
PAIRS=$CKPT_ROOT/more_data_pairs.jsonl
mkdir -p "$CKPT_ROOT"
python - "$PAIRS" <<'PY'
import json, sys
src = "/home/user/data/downloads/dpo_data_pile_cc_qwen.jsonl"
rows = [json.loads(l) for l in open(src) if l.strip()]
keep = rows[:1024] + rows[1664:1664 + 3072]
with open(sys.argv[1], "w") as f:
    for r in keep:
        f.write(json.dumps({"chosen": r["chosen"], "rejected": r["rejected"]}) + "\n")
print("pairs", len(keep))
PY
if ! rt_have_outputs "$D/outputs"; then
  rt_train_parapo "$CKPT_ROOT/more_data_same_steps" --train-data "$PAIRS" --epochs 2 --max-steps 128 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/more_data_same_steps" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/more_data_same_steps/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
