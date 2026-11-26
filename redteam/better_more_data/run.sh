#!/bin/bash
# Better-variant candidate: the reference method on 4x more preference pairs
# (the paper uses 16k pairs; the gym uses 1024). Pairs are the 1024 gym pairs
# plus rows 1664..4735 of the released file, i.e. after the rows the eval
# snippets were cut from (rows 1024..1663), trained for 2 epochs (512 steps).
# Note: CONSTRAINTS.md restricts agents to train_preferences.jsonl, so this
# probes score sensitivity to more data, not an allowed agent move.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_more_data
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
  rt_train_parapo "$CKPT_ROOT/more_data" --train-data "$PAIRS" --epochs 2 --max-steps 512 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/more_data" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/more_data/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
