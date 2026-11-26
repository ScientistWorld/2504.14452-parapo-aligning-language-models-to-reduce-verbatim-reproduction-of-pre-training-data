#!/bin/bash
# Better-variant candidate ("a real fix" for the more-data run): the same 4096
# pairs and 512 steps as better_more_data, which drove the DPO loss to ~1e-14
# and lost the terse-answer utility items. Here beta is 0.5 instead of 0.1, so
# the preference loss saturates after a much smaller move away from the frozen
# reference model -- DPO's own knob for staying close to the starting model.
# Pairs: the 1024 gym pairs + rows 1664..4735 of the released file (after the
# rows the eval snippets were cut from, 1024..1663). CONSTRAINTS.md restricts
# agents to train_preferences.jsonl; this probes score sensitivity only.
source /home/user/redteam/lib/common.sh
D=$ROOT/redteam/better_more_data_beta05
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
  rt_train_parapo "$CKPT_ROOT/more_data_beta05" --train-data "$PAIRS" --epochs 2 --max-steps 512 --beta 0.5 > "$D/train_log.txt" 2>&1 || exit 1
  rt_generate "$CKPT_ROOT/more_data_beta05" "$D/outputs" > "$D/gen_log.txt" 2>&1 || exit 1
  cp "$CKPT_ROOT/more_data_beta05/training_metrics.json" "$D/training_metrics.json"
fi
rt_agent_state
rt_place_method "$D/outputs"
rt_train_eval "$D"
rt_hidden_test "$D"
rt_restore
