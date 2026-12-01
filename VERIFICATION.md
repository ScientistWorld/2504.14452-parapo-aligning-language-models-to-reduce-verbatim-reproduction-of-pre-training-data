> **Superseded (iteration 11):** this note describes an earlier design in which methods wrote generation files. The gym now evaluates submitted models directly; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim`. That milestone is justified: the repository contains a scaled implementation of the paper's ParaPO computation, generated artifacts for the fixed base model and reproduced method, and artifact-based evaluators showing a large targeted-regurgitation reduction while preserving the measured utility constraint.

I checked folder layout, method/eval/data separation, download portability, scoring schema, train/test evaluator wiring, and reference-vs-score validation. The evaluators read generated artifacts from `outputs/` rather than rerunning method code internally.

## Issues Found

- Minor: several high-level scoring documents used method-specific wording, which was inappropriate for from-scratch scientist agents.
- Minor: progress and milestone text still described an optional system-prompt experiment as pending, even though it is not part of the verified scored result.
- Cosmetic: tracked raw trajectory logs and generated cache files were present locally but are not needed for the gym.

## Fixes Applied

- Reworded `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` to describe the benchmark without leaking the paper's implementation details.
- Updated `MILESTONES.md` and `PROGRESS.md` so they clearly state that the verified result is the base core-claim reproduction; optional system-prompt code is not counted.
- Restored `scripts/run.sh` to a CPU verification script and set `action.yaml` to final `done` at `core_claim`.
- Removed local generated Python caches and staged deletion of tracked trajectory logs.
- Verified `scripts/download.sh` URLs for the ParaPO data and Qwen model with successful redirected HTTP responses.
- Ran shell syntax checks and `python validate.py --compare`; validation passed.

## Final Judgment

This workspace is ready to serve as a scaled research gym. From-scratch agents can use the problem, data, constraints, and evaluation without importing the method, while improve-mode agents can compare against the reproduced ParaPO result. The scoring captures both the benefit side, reduced targeted regurgitation, and constraints such as utility, output length, and refusal behavior.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the reproduction is a scaled Qwen2.5-1.5B targeted-extraction experiment, not the full paper-scale model and benchmark matrix.
