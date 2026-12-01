# Reproduction Milestones

**Current: core_claim_plus**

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
- Added optional code for a system-prompt ParaPO runner, but no scored system-prompt result is included in the verified milestone.
- Kept the milestone at `core_claim` because the completed evidence is the base ParaPO targeted-regurgitation reproduction.

### [2026-12-01] - core_claim_plus (iteration 11, hardening)
- Reference restored to the paper's method and settings: the 1.5B target model re-selects its memorized pairs (8,816 of 14,800), then full-parameter DPO at lr 5e-7, batch 64, β 0.1. The paper's 500-step budget is kept with 4 epochs.
- Hidden test (the evaluator runs the submitted model): held-out memorized regurgitation 70.6 → 59.2%, paper's web extraction set 51.5 → 46.7%, three seeds within 1 point. MMLU / GSM8K forgetting 2.7 / 5.9%. Quotation recall drops (27% of the base model's lost), as in the paper.
- Paper contrasts reproduced: training on paraphrases does not lower held-out regurgitation (67.0%); ParaPO on non-memorized segments helps less (65.8%).
- Divergence: training on paraphrases lowers web regurgitation (39.1%), at a large utility cost.
- See HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim_plus`: the core claim on two regurgitation sets, the paper's baseline and memorized-segment ablation, and the utility / quotation trade-off. Not reproduced: book and creative-writing extraction, unlearning on BookSum, and the system-prompt and data-mix variants.
