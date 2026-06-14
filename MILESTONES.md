# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 00:35] - none
- Read the paper and official repository.
- Implemented a scaled ParaPO reproduction using released Qwen preference pairs, Qwen2.5-1.5B-Instruct, LoRA DPO, baseline/method generation, and method-agnostic targeted-regurgitation evaluation.
- Preparing the first GPU test job; no method run has completed yet.

### [2026-06-14 00:49] - method_runs
- GPU smoke job completed successfully.
- The ParaPO DPO implementation trained for 64 optimizer steps and generated held-out targeted-continuation outputs.
- Targeted regurgitation decreased from 61.25% for the base model to 45.625% for the ParaPO LoRA model on 160 held-out snippets.

### [2026-06-14 00:58] - core_claim
- Follow-up GPU job completed the scaled two-epoch ParaPO LoRA run, baseline generation, method generation, utility generation, and evaluator.
- Targeted regurgitation decreased from 61.25% for the base Qwen2.5-1.5B-Instruct model to 5.0% for the ParaPO LoRA model on 160 held-out snippets.
- The utility constraint stayed fixed at 60.0% for both base and ParaPO outputs on the fixed simple QA set.
- `python validate.py --compare` passed, including import separation and output-based evaluation checks.

## Stop Justification
- Stopped at `core_claim`. Higher milestones would require broader reproduction of the paper's 7B/8B experiments, web/book extraction suites, creative-writing suite, utility benchmarks, and system-prompt variant.
