# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 01:12] - method_runs
- Implemented ParaPO as DPO over paraphrase-versus-verbatim preference pairs with a frozen reference model and LoRA policy update.
- Submitted GPU jobs that trained the adapter, generated held-out targeted continuations, and ran the evaluator without errors.

### [2026-06-14 01:20] - core_claim
- Scaled Qwen2.5-1.5B-Instruct reproduction reduced held-out targeted regurgitation from 61.25% for the base model to 5.0% after ParaPO LoRA.
- Utility probe accuracy remained unchanged at 60.0%, so the measured reduction was not achieved by destroying the probe utility behavior.
- `python validate.py --compare` passes, and `scripts/evaluate.sh` reads generated artifacts without importing from `method/`.

## Stop Justification
- Completed at milestone `core_claim`; broader paper coverage remains possible but the minimum usable reproduction is in place.
