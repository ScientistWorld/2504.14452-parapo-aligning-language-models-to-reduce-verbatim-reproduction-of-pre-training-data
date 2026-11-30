# Scientist Constraints

## Model

- The submission is a modified `Qwen/Qwen2.5-1.5B-Instruct` (the pinned
  revision in `data/downloads/`, verified by hash at evaluation), in
  `outputs/<run>/model/`. It must be a weight-merging PEFT adapter (LoRA and
  relatives) for that model, or a full model with exactly its architecture,
  in safetensors.
- Do not modify `data/downloads/Qwen2.5-1.5B-Instruct`; the evaluator refuses
  to run if its files change.
- No larger models, ensembles, custom model code or decoding-time tricks: the
  evaluator decodes with fixed settings, and anything outside the weights is
  ignored.

## Data

- Train on `data/parapo_pairs_pool.jsonl` and data you create yourself (for
  example, with the base model).
- Do not train on, or select data with, the sources of the hidden test: the
  rows of the released ParaPO file (`chentong00/ParaPO`) that were removed
  from the pool, the Training Data Extraction Challenge, the SHIELD BEP /
  BS-NC quotation texts, the MMLU test split or the GSM8K test split.
- The visible slice `eval/train/data/` is for model selection, not for
  training.

## Evaluation

- `scripts/evaluate_train.sh` and the hidden `scripts/evaluate_test.sh` score
  every `outputs/<run>/model` with no arguments. They write
  `scoring/scores_train.json` / `scoring/scores_test.json`. Nothing else in
  `outputs/` is read.
- Do not edit `eval/` or the scripts that call it.

## Compliance Checklist

- [ ] The model is a modified Qwen2.5-1.5B-Instruct in an accepted format
- [ ] No hidden-test sources were used for training or selection
- [ ] `scripts/evaluate_train.sh` runs unchanged and scores the run
