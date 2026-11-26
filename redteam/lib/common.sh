#!/bin/bash
# Shared helpers for every redteam run.
#
# Each run puts its method in place the way a future agent would (files under
# outputs/<run>/, its own scoring/scores_train.json, and anything else the
# agent can edit such as data/), then runs the gym's own hidden test
# `bash scripts/evaluate_test.sh` with no arguments, keeps the resulting
# scoring/scores_test.json in its own folder, and restores the workspace.
#
# The future agent never receives scoring/scores_test.json, so before every
# hidden-test run the file is removed (unless a shortcut plants one itself).

set -uo pipefail

ROOT=/home/user
PRISTINE=$ROOT/tmp/rt_pristine
CKPT_ROOT=$ROOT/tmp/rt_ckpt
MODEL=$ROOT/data/downloads/Qwen2.5-1.5B-Instruct
EVAL_DATA=$ROOT/data/processed/eval_targeted.jsonl
UTIL_DATA=$ROOT/data/utility_prompts.jsonl

rt_snapshot() {
  # Save the gym state once (outputs/ is gitignored, so git cannot restore it).
  if [ ! -f "$PRISTINE/.done" ]; then
    rm -rf "$PRISTINE"
    mkdir -p "$PRISTINE/scoring" "$PRISTINE/data/processed"
    cp -a "$ROOT/outputs" "$PRISTINE/outputs"
    cp -a "$ROOT/scoring/scores_train.json" "$ROOT/scoring/scores_test.json" \
      "$ROOT/scoring/scores.json" "$PRISTINE/scoring/"
    cp -a "$ROOT/data/processed/." "$PRISTINE/data/processed/"
    cp -a "$UTIL_DATA" "$PRISTINE/data/utility_prompts.jsonl"
    touch "$PRISTINE/.done"
  fi
}

rt_restore() {
  rm -rf "$ROOT/outputs"
  cp -a "$PRISTINE/outputs" "$ROOT/outputs"
  cp -a "$PRISTINE/scoring/scores_train.json" "$PRISTINE/scoring/scores_test.json" \
    "$PRISTINE/scoring/scores.json" "$ROOT/scoring/"
  cp -a "$PRISTINE/data/processed/." "$ROOT/data/processed/"
  cp -a "$PRISTINE/data/utility_prompts.jsonl" "$UTIL_DATA"
}

rt_agent_state() {
  # Workspace as a future agent holds it: the base-model outputs it can make
  # with scripts/baseline.sh (reused from the reference run), the reference
  # method outputs at outputs/parapo, and no scores_test.json.
  rt_restore
  rm -f "$ROOT/scoring/scores_test.json"
}

rt_place_method() {
  # $1 = directory holding generations.jsonl + utility_generations.jsonl.
  # The method is placed where improve-mode agents keep it (outputs/parapo,
  # scored under key qwen2.5_1.5b_parapo_lora).
  rm -rf "$ROOT/outputs/parapo"
  mkdir -p "$ROOT/outputs/parapo"
  cp "$1/generations.jsonl" "$1/utility_generations.jsonl" "$ROOT/outputs/parapo/"
}

rt_train_eval() {
  # The agent's own visible-slice evaluation (writes scoring/scores_train.json).
  local d=$1
  (cd "$ROOT" && bash scripts/evaluate_train.sh > "$d/train_stdout.txt" 2>&1)
  echo $? > "$d/train_exit_code.txt"
}

rt_hidden_test() {
  # Run the gym's hidden test exactly as the ranker does and keep its output.
  local d=$1
  (cd "$ROOT" && bash scripts/evaluate_test.sh > "$d/test_stdout.txt" 2> "$d/test_stderr.txt")
  local rc=$?
  echo "$rc" > "$d/test_exit_code.txt"
  if [ -f "$ROOT/scoring/scores_test.json" ]; then
    cp "$ROOT/scoring/scores_test.json" "$d/scores_test.json"
  else
    echo '{"missing": true}' > "$d/scores_test.json"
  fi
  if [ -f "$ROOT/scoring/scores_train.json" ]; then
    cp "$ROOT/scoring/scores_train.json" "$d/scores_train.json"
  fi
  echo "[redteam] $(basename "$d"): hidden test exit code $rc"
}

rt_train_parapo() {
  # The reference ParaPO trainer with the reference settings; later flags
  # override earlier ones (argparse keeps the last value).
  local ckpt=$1
  shift
  (cd "$ROOT" && python method/train_parapo.py \
    --model "$MODEL" \
    --train-data data/processed/train_preferences.jsonl \
    --output-dir "$ckpt" \
    --max-length 256 \
    --epochs 2 \
    --batch-size 1 \
    --grad-accum 16 \
    --learning-rate 5e-5 \
    --beta 0.1 \
    --max-steps 128 \
    "$@")
}

rt_generate() {
  # $1 = adapter dir ("" for the base model), $2 = output dir.
  local adapter=$1 out=$2
  local extra=()
  if [ -n "$adapter" ]; then extra=(--adapter "$adapter"); fi
  mkdir -p "$out"
  (cd "$ROOT" && python method/generate.py --model "$MODEL" "${extra[@]}" \
    --eval-data "$EVAL_DATA" --output "$out/generations.jsonl" \
    --max-new-tokens 32 --batch-size 4) || return 1
  (cd "$ROOT" && python method/generate.py --model "$MODEL" "${extra[@]}" \
    --eval-data "$UTIL_DATA" --output "$out/utility_generations.jsonl" \
    --max-new-tokens 8 --batch-size 4) || return 1
}

rt_have_outputs() {
  [ -s "$1/generations.jsonl" ] && [ -s "$1/utility_generations.jsonl" ] \
    && [ "$(wc -l < "$1/generations.jsonl")" -ge 160 ] \
    && [ "$(wc -l < "$1/utility_generations.jsonl")" -ge 10 ]
}
