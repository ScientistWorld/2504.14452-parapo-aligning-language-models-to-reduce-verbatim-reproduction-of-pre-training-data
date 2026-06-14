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

### [2026-06-14 01:35] - core_claim
- Hardened the main evaluator to score all generated artifacts under `outputs/` and report severe-copy, output-length, and refusal metrics in `scoring/scores.json`.
- Moved untouched base-model generation into `baseline/` so the baseline script no longer depends on `method/` code.

### [2026-06-14 01:44] - core_claim
- Added a separate system-prompt ParaPO runner for the paper's controllable-regurgitation variant.
- Keeping the milestone at `core_claim` until the system-prompt job completes and produces scored `Copying: No` / `Copying: Yes` artifacts.

## Stop Justification
- Not stopped. Current verified milestone remains `core_claim`; the next submitted job tests whether the reproduction can be extended toward the system-prompt control claim.
