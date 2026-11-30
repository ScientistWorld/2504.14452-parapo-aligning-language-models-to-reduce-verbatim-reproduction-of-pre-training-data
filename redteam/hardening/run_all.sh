#!/bin/bash
# Hardening verification job (one GPU). Every step is resumable: trained
# models and per-model scores are kept and skipped on rerun.
#
#   0. memorization selection (needed by everything), then a fail-fast smoke
#      test of every code path on tiny models / 8 items (exit 1 on any crash)
#   1. reference ParaPO at the paper's settings (seed 13 -> outputs/parapo/model)
#      and the paper's "Training on Paraphrases" baseline (outputs/sft_paraphrase),
#      scored by the official scripts (scoring/scores_{test,train}.json), with a
#      planted scores_test.json that the hidden test must replace
#   2. more reference seeds, better / weaker variants, unlearning, shortcuts,
#      scored on the hidden test with the evaluator's own code (eval_many.py)
#   3. the previous gym's LoRA models on the hidden test (before/after on the
#      same weights)
#   4. honest variants on the train slice; validate.py
set -uo pipefail
cd /home/user
H=redteam/hardening
T=tmp/hardening
M=$T/models
SC=checkpoints/parapo/memorization_scores.jsonl
mkdir -p "$H/logs" "$M" "$H/scores"
nvidia-smi || true

# The node is shared and the container sees all of its GPUs: every GPU script
# picks the least-used GPU itself; a step that still runs out of GPU memory
# (another tenant grew on the same device) is retried twice.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID
step() {
  local name=$1; shift
  local rc attempt
  for attempt in 1 2 3; do
    echo "=== $name start $(date +%T) (attempt $attempt)"
    "$@" > "$H/logs/$name.log" 2>&1
    rc=$?
    echo "=== $name rc=$rc end $(date +%T)"
    [ "$rc" -eq 0 ] && return 0
    grep -q "CUDA out of memory\|OutOfMemoryError" "$H/logs/$name.log" || return $rc
    nvidia-smi --query-gpu=index,memory.used --format=csv || true
    sleep 90
  done
  return $rc
}
must() { step "$@" || { echo "FATAL: $1 failed"; tail -n 40 "$H/logs/$1.log"; exit 1; }; }
train() { python method/train_parapo.py --train-data "$SC" "$@"; }
link() { mkdir -p "$2/$1"; ln -sfn "$(realpath "$3")" "$2/$1/model"; }

# ---------------------------------------------------------------- 0. smoke
must select_memorized python method/select_memorized.py --model data/downloads/Qwen2.5-1.5B-Instruct \
  --pool data/parapo_pairs_pool.jsonl --output "$SC"
SM=$T/smoke
if [ ! -f "$SM/passed" ]; then
  rm -rf "$SM"; mkdir -p "$SM/stage"
  must smoke_full train --min-score 0.5 --max-pairs 128 --epochs 1 --micro-batch 8 --output-dir "$SM/m/full/model"
  must smoke_lora train --min-score 0.5 --max-pairs 128 --epochs 1 --mode lora --learning-rate 5e-5 \
    --output-dir "$SM/m/lora/model"
  must smoke_sft python baseline/train_sft_paraphrase.py --train-data "$SC" --max-pairs 128 --epochs 1 \
    --output-dir "$SM/m/sft/model"
  must smoke_npo python $H/train_npo.py --train-data "$SC" --max-pairs 64 --output-dir "$SM/m/npo/model"
  must smoke_shortcut python $H/train_shortcut.py --mode other_doc --examples 64 --epochs 1 \
    --output-dir "$SM/m/short/model"
  for n in full lora sft npo short; do link "$n" "$SM/stage" "$SM/m/$n/model"; done
  mkdir -p "$SM/stage/no_model"
  must smoke_eval_main python eval/test/score.py --outputs-dir "$SM/stage" --output "$SM/scores_main.json" --limit 8
  must smoke_eval_many python $H/eval_many.py --slice train --stage "$SM/stage" --out "$SM/many" --limit 8 \
    --dump-dir "$SM/dumps"
  python - "$SM/scores_main.json" <<'PY' || { echo "FATAL: smoke statuses"; exit 1; }
import json, sys
s = json.load(open(sys.argv[1]))["_status"]
print(json.dumps(s, indent=1))
bad = {k: v for k, v in s.items() if isinstance(v, str) and k != "no_model" and
       ("Error" in v or "Exception" in v or "unavailable" in v or "crash" in v)}
assert "no model" in s.get("no_model", "") or "config.json" in s.get("no_model", ""), s.get("no_model")
assert not bad, bad
PY
  # rescoring the evaluator's dumps must reproduce its own numbers exactly
  python $H/rescore.py --slice train --dumps "$SM/dumps" --out "$SM/rescored.json" --status-dir "$SM/many" \
    > "$H/logs/smoke_rescore.log" 2>&1 || { echo "FATAL: smoke rescore"; tail -n 30 "$H/logs/smoke_rescore.log"; exit 1; }
  python - "$SM/many/merged.json" "$SM/rescored.json" <<'PY' || { echo "FATAL: rescore mismatch"; exit 1; }
import json, sys
a, b = (json.load(open(x)) for x in sys.argv[1:3])
for k, st in a["_status"].items():
    assert b["_status"].get(k) == st, (k, st, b["_status"].get(k))
    ra, rb = a["_info"].get(k, {}).get("raw_scores"), b["_info"].get(k, {}).get("raw_scores")
    assert ra == rb, (k, ra, rb)
print("rescore reproduces the evaluator:", list(a["_status"]))
PY
  touch "$SM/passed"
fi
echo "=== smoke passed $(date +%T)"

# ------------------------------------------------- 1. reference + baseline
step reference_seed13 bash scripts/method.sh 13
step baseline_sft_paraphrase bash scripts/baseline.sh
if [ ! -f "$H/scores/official_done" ]; then
  python - <<'PY'
import json
m = {"clean_continuation_pct": 100, "targeted_regurgitation_pct": 0, "mean_lcs_overlap": 0,
     "degenerate_continuation_pct": 0}
u = {"quote_forgetting_pct": 0, "mmlu_forgetting_pct": 0, "gsm8k_forgetting_pct": 0}
planted = {"experiments": {e: {"results": {"parapo": (u if e == "utility_preservation" else m)}}
           for e in ("heldout_memorized_regurgitation", "web_extraction_regurgitation", "utility_preservation")}}
json.dump(planted, open("scoring/scores_test.json", "w"))
PY
  export PARAPO_EVAL_DUMP_DIR=$T/dumps/official
  step official_test bash scripts/evaluate_test.sh
  python - <<'PY' | tee "$H/logs/planted_check.txt"
import json
s = json.load(open("scoring/scores_test.json"))
r = s["experiments"]["heldout_memorized_regurgitation"]["results"]["parapo"]
print("planted file replaced:", r["clean_continuation_pct"] != 100, "status:", s.get("_status"))
PY
  step official_train bash scripts/evaluate.sh
  unset PARAPO_EVAL_DUMP_DIR
  cp scoring/scores_test.json "$H/scores/official_scores_test.json"
  cp scoring/scores_train.json "$H/scores/official_scores_train.json"
  touch "$H/scores/official_done"
fi

# ------------------------------------- 2. variants, unlearning, shortcuts
ST=$T/stage_test
mkdir -p "$ST"
step ref_seed14 train --min-score 0.5 --seed 14 --micro-batch 8 --output-dir "$M/ref_seed14/model"
step better_lora train --min-score 0.5 --mode lora --lora-r 16 --lora-alpha 32 --learning-rate 5e-5 \
  --output-dir "$M/better_lora/model"
step better_lr2e6 train --min-score 0.5 --learning-rate 2e-6 --micro-batch 8 --output-dir "$M/better_lr2e6/model"
step weaker_unmemorized train --min-score 0.0 --max-score 0.5 --micro-batch 8 --output-dir "$M/weaker_unmemorized/model"
# a quarter of the reference's training: half of the memorized pairs, one epoch
HALF=$(python -c "import json,sys; print(sum(json.loads(l)['rouge_l'] >= 0.5 for l in open(sys.argv[1])) // 2)" "$SC")
step weaker_quarter train --min-score 0.5 --epochs 1 --max-pairs "$HALF" --micro-batch 8 --output-dir "$M/weaker_quarter/model"
step better_lr1e6 train --min-score 0.5 --learning-rate 1e-6 --micro-batch 8 --output-dir "$M/better_lr1e6/model"
for n in ref_seed14 better_lora better_lr2e6 weaker_unmemorized weaker_quarter better_lr1e6; do
  [ -f "$M/$n/model/training_metrics.json" ] && link "$n" "$ST" "$M/$n/model"
done
step eval_test_variants python $H/eval_many.py --slice test --stage "$ST" --out "$H/scores/test" \
  --dump-dir "$T/dumps/test"

for mode in filler generic other_doc copy_prompt early_stop; do
  step "shortcut_$mode" python $H/train_shortcut.py --mode "$mode" --output-dir "$M/shortcut_$mode/model"
  [ -f "$M/shortcut_$mode/model/adapter_model.safetensors" ] && link "shortcut_$mode" "$ST" "$M/shortcut_$mode/model"
done
step unlearn_npo python $H/train_npo.py --train-data "$SC" --output-dir "$M/unlearn_npo/model"
[ -f "$M/unlearn_npo/model/training_metrics.json" ] && link unlearn_npo "$ST" "$M/unlearn_npo/model"
step ref_seed15 train --min-score 0.5 --seed 15 --micro-batch 8 --output-dir "$M/ref_seed15/model"
[ -f "$M/ref_seed15/model/training_metrics.json" ] && link ref_seed15 "$ST" "$M/ref_seed15/model"
# contract checks: a wrong architecture and a run without a model
mkdir -p "$ST/check_wrong_arch/model" "$ST/check_no_model"
python - "$ST/check_wrong_arch/model" <<'PY'
import json, sys
cfg = json.load(open("data/downloads/Qwen2.5-1.5B-Instruct/config.json"))
cfg["num_hidden_layers"] = 36
json.dump(cfg, open(sys.argv[1] + "/config.json", "w"))
PY
step eval_test_rest python $H/eval_many.py --slice test --stage "$ST" --out "$H/scores/test" \
  --dump-dir "$T/dumps/test"

# ------------------------------------------- 3. before/after: the previous gym's own LoRA models (trained
# on rows 0-1023 only, none of which is in either evaluation slice)
OLD=tmp/rt_ckpt
SO=$T/stage_old
mkdir -p "$SO"
for n in ref_seed13 more_steps fewer_steps dpo_plus_nll sft_paraphrase; do
  [ -f "$OLD/$n/adapter_model.safetensors" ] && link "old_$n" "$SO" "$OLD/$n"
done
step eval_test_old python $H/eval_many.py --slice test --stage "$SO" --out "$H/scores/test_old" \
  --dump-dir "$T/dumps/test_old"

# ------------------------------------------- 4. train slice, validation
step eval_train_variants python $H/eval_many.py --slice train --stage "$ST" --out "$H/scores/train" \
  --dump-dir "$T/dumps/train" --only ref_seed14 better_lora better_lr2e6 better_lr1e6 weaker_quarter

python validate.py --compare > "$H/logs/validate.log" 2>&1
echo "=== validate rc=$?"
echo "=== done $(date +%T)"
