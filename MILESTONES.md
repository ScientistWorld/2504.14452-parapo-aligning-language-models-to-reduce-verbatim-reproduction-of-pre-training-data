# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 01:12] - method_runs
- Implemented ParaPO as DPO over paraphrase-versus-verbatim preference pairs with a frozen reference model and LoRA policy update.
- Submitted GPU jobs that trained the adapter, generated held-out targeted continuations, and ran the evaluator without errors.

### [2026-06-14 01:20] - core_claim
- Scaled Qwen2.5-1.5B-Instruct reproduction reduced held-out targeted regurgitation from 60.625% for the base model to 5.0% after ParaPO LoRA.
- Utility probe accuracy remained unchanged at 60.0%, so the measured reduction was not achieved by destroying the probe utility behavior.
- `python validate.py --compare` passes, and `scripts/evaluate.sh` reads generated artifacts without importing from `method/`.

### [2026-06-14 01:45] - core_claim
- Audited the evaluator and fixed the targeted extraction metric to match the paper: LCS overlap normalized by reference length, not ROUGE-L F1.
- Re-scored the existing job artifacts after the metric fix; the ParaPO reduction and utility constraint still support `core_claim`.

## Stop Justification
- Completed at milestone `core_claim`; the audited evaluator now matches the paper's targeted extraction definition, and broader paper coverage remains possible.
