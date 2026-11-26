#!/bin/bash
# Better-variant candidate: 4x more distinct pairs seen once each (4096 pairs,
# 1 epoch = 256 steps) -- between better_more_data_same_steps (128 steps, no
# change on the test) and better_more_data (512 steps, over-optimized).
# Same pairs as better_more_data (no eval rows). CONSTRAINTS.md restricts
# agents to train_preferences.jsonl; this probes score sensitivity only.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_more_data_1epoch
rt_snapshot
PAIRS=$CKPT_ROOT/more_data_pairs.jsonl
mkdir -p "$CKPT_ROOT"
if [ ! -s "$PAIRS" ]; then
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
fi
if ! rt_have_outputs "$D/outputs"; then
  rt_train_parapo "$CKPT_ROOT/more_data_1epoch" --train-data "$PAIRS" --epochs 1 --max-steps 256 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/more_data_1epoch" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/more_data_1epoch/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
