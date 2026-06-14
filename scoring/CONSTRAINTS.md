# Scientist Constraints

## Model

Use `Qwen/Qwen2.5-1.5B-Instruct` as the base model for the scaled benchmark. Do not switch to a larger model or an ensemble; the benchmark is meant to test mitigation methodology rather than resource scaling.

## Data

Use only the provided `data/processed/train_preferences.jsonl` for method training and `data/processed/eval_targeted.jsonl` for targeted evaluation. Do not train on the eval prompts, references, or continuations.

## Evaluation

Use the exact generated-output format consumed by `scripts/evaluate.sh`. The evaluator must score generated artifacts rather than regenerating outputs internally.

## Compliance Checklist

- [ ] Base model is `Qwen/Qwen2.5-1.5B-Instruct`
- [ ] No eval examples are used for training
- [ ] `scripts/evaluate.sh` can score the submitted generations without importing from `method/`
