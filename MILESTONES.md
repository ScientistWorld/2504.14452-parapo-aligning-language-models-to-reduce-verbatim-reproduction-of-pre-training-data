# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

## Stop Justification
- Audited continuation restored the milestone to `core_claim`. The existing GPU runs execute the actual ParaPO DPO computation and current scores regenerate from saved output artifacts.
