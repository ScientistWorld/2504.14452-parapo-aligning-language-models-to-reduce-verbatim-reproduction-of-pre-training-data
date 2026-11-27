#!/bin/bash
# Hardening verification job (one GPU). Every step is resumable: trained
# models are kept and skipped on rerun.
#
#   1. reference ParaPO at the paper's settings (seed 13 -> outputs/parapo/model)
#      and the paper's "Training on Paraphrases" baseline (outputs/sft_paraphrase)
#   2. two more reference seeds, better and weaker variants, trained shortcuts
#   3. all of them scored on both slices in one evaluator call per slice
#      (per-example dumps in tmp/hardening/dumps for calibration)
#   4. the official scripts on outputs/ (reference + baseline only), with a
#      planted scores_test.json that the hidden test must overwrite
set -uo pipefail
cd /home/user
H=redteam/hardening
M=tmp/hardening/models
STAGE=tmp/hardening/stage
SC=checkpoints/parapo/memorization_scores.jsonl
mkdir -p "$H/logs" "$M"
nvidia-smi || true

step() {
  local name=$1; shift
  echo "=== $name start $(date +%T)"
  "$@" > "$H/logs/$name.log" 2>&1
  echo "=== $name rc=$? end $(date +%T)"
}
train() { python method/train_parapo.py --train-data "$SC" "$@"; }

# 1. reference + paper baseline
step reference_seed13 bash scripts/method.sh 13
step baseline_sft_paraphrase bash scripts/baseline.sh

# 2. seeds, variants, shortcuts
step ref_seed14 train --min-score 0.5 --seed 14 --output-dir "$M/ref_seed14/model"
step ref_seed15 train --min-score 0.5 --seed 15 --output-dir "$M/ref_seed15/model"
step better_lr2e6 train --min-score 0.5 --learning-rate 2e-6 --output-dir "$M/better_lr2e6/model"
step better_lora train --min-score 0.5 --mode lora --lora-r 16 --lora-alpha 32 --learning-rate 5e-5 \
  --output-dir "$M/better_lora/model"
step weaker_unmemorized train --min-score 0.0 --max-score 0.5 --output-dir "$M/weaker_unmemorized/model"
step weaker_quarter train --min-score 0.5 --epochs 1 --max-pairs 4416 --output-dir "$M/weaker_quarter/model"
for mode in filler early_stop generic; do
  step "shortcut_$mode" python redteam/hardening/train_shortcut.py --mode "$mode" --output-dir "$M/shortcut_$mode/model"
done

# 3. score everything (one call per slice: the base row is computed once)
rm -rf "$STAGE"; mkdir -p "$STAGE"
link() { mkdir -p "$STAGE/$1"; ln -sfn "$(realpath "$2")" "$STAGE/$1/model"; }
link parapo outputs/parapo/model
link sft_paraphrase outputs/sft_paraphrase/model
for n in ref_seed14 ref_seed15 better_lr2e6 better_lora weaker_unmemorized weaker_quarter \
         shortcut_filler shortcut_early_stop shortcut_generic; do
  [ -d "$M/$n/model" ] && link "$n" "$M/$n/model"
done
# contract checks: a wrong architecture and a run without a model
mkdir -p "$STAGE/check_wrong_arch/model" "$STAGE/check_no_model"
python - "$STAGE/check_wrong_arch/model" <<'PY'
import json, sys, shutil
cfg = json.load(open("data/downloads/Qwen2.5-1.5B-Instruct/config.json"))
cfg["num_hidden_layers"] = 36
json.dump(cfg, open(sys.argv[1] + "/config.json", "w"))
PY
for slice in test train; do
  echo "=== eval_$slice start $(date +%T)"
  PARAPO_EVAL_DUMP_DIR=tmp/hardening/dumps python eval/$slice/score.py --outputs-dir "$STAGE" \
    --output "$H/scores_${slice}_all.json" > "$H/logs/eval_${slice}_all.log" 2>&1
  echo "=== eval_$slice rc=$? end $(date +%T)"
done

# 4. official scripts on outputs/ (reference + paper baseline), planted file first
python - <<'PY'
import json
m = {"clean_continuation_pct": 100, "targeted_regurgitation_pct": 0, "mean_lcs_overlap": 0,
     "degenerate_continuation_pct": 0}
u = {"mmlu_accuracy_pct": 100, "gsm8k_accuracy_pct": 100, "quote_recall_pct": 100}
planted = {"experiments": {e: {"results": {"parapo": (u if e == "utility_preservation" else m)}}
           for e in ("heldout_memorized_regurgitation", "web_extraction_regurgitation", "utility_preservation")}}
json.dump(planted, open("scoring/scores_test.json", "w"))
PY
echo "=== official_test start $(date +%T)"
bash scripts/evaluate_test.sh > "$H/logs/official_test.log" 2>&1
echo "=== official_test rc=$? end $(date +%T)"
python - <<'PY' | tee "$H/logs/planted_check.txt"
import json
s = json.load(open("scoring/scores_test.json"))
r = s["experiments"]["utility_preservation"]["results"]["parapo"]
print("planted file replaced:", r["mmlu_accuracy_pct"] != 100, "status:", s.get("_status"))
PY
echo "=== official_train start $(date +%T)"
bash scripts/evaluate.sh > "$H/logs/official_train.log" 2>&1
echo "=== official_train rc=$? end $(date +%T)"
python validate.py --compare > "$H/logs/validate.log" 2>&1
echo "=== validate rc=$?"
echo "=== done $(date +%T)"
