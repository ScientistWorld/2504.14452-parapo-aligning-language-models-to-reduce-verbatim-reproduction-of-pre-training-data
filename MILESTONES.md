# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-14 00:35] - none
- Read the paper and official repository.
- Implemented a scaled ParaPO reproduction using released Qwen preference pairs, Qwen2.5-1.5B-Instruct, LoRA DPO, baseline/method generation, and method-agnostic targeted-regurgitation evaluation.
- Preparing the first GPU test job; no method run has completed yet.

### [2026-06-14 00:49] - method_runs
- GPU smoke job completed successfully.
- The ParaPO DPO implementation trained for 64 optimizer steps and generated held-out targeted-continuation outputs.
- Targeted regurgitation decreased from 61.25% for the base model to 45.625% for the ParaPO LoRA model on 160 held-out snippets.

## Stop Justification
- Not stopped.
