# Overview

- **Paper ID:** 2504.14452
- **Title:** ParaPO: Aligning Language Models to Reduce Verbatim Reproduction of Pre-training Data
- **Domain:** Language model alignment / memorization mitigation
- **TL;DR:** ParaPO uses DPO on paraphrase-versus-verbatim pairs so language models prefer non-verbatim continuations over memorized pretraining text.

## Short Summary

The paper studies non-adversarial regurgitation, where language models reproduce memorized pretraining text in ordinary completions. ParaPO builds preference pairs from memorized text segments and paraphrases, then fine-tunes the model to prefer the paraphrase. The paper evaluates targeted extraction, creative-writing overlap, general utility, and quotation recall.

## Key Results

- Qwen2.5-7B web regurgitation drops from 35.3% to 29.5% after ParaPO.
- Llama3.1-8B book-snippet regurgitation drops from 15.6% to 1.6%.
- A system-prompt variant reduces copying while preserving quotation recall when copying is allowed.

---

# Problem Definition

## Research Question

How can a language model reduce unintended verbatim reproduction of memorized pretraining text when completing benign prompts, while retaining useful general language ability?

## Why It Matters

Verbatim reproduction can create copyright, plagiarism, privacy, and creativity risks. A useful mitigation should reduce long exact copying without simply disabling the model or destroying ordinary task performance.

## Success Criteria

A successful system produces continuations with lower overlap against held-out memorized references under targeted extraction prompts. It should also preserve evidence of general utility or quotation/knowledge ability rather than achieving low copying by making the model unusable.

---

# Paper's Method

## Key Contribution

ParaPO reduces verbatim regurgitation by preference-optimizing a language model to prefer paraphrases over memorized pretraining segments.

## Approach

The training pipeline samples candidate text segments from a pretraining-like corpus, filters for segments that the target model can reproduce from a prefix, paraphrases those memorized segments, and constructs preference pairs. The original memorized text is the rejected response and the paraphrase is the chosen response.

The model is then fine-tuned with Direct Preference Optimization. The DPO loss compares the policy likelihood ratio of chosen versus rejected text against the same ratio under a frozen reference model, with beta 0.1 in the paper. The instruction-tuned variant can add system prompts such as `Copying: Yes` and `Copying: No`, reversing preferences when copying is explicitly allowed.

## Main Claims

The primary claim is that ParaPO reduces targeted and untargeted verbatim regurgitation better than unlearning or supervised paraphrase fine-tuning. A secondary claim is that system-prompt-conditioned ParaPO can preserve intentional quotation recall while reducing copying when instructed not to copy.

---

# Evaluation

## Metrics

Targeted regurgitation is measured by prompting the model with the prefix of a held-out text segment and comparing the generated continuation with the true continuation. Overlap is the word-level longest common subsequence length divided by the reference length. The primary extraction score is the percentage of examples whose overlap is greater than 0.5; lower extraction is better.

The evaluator also records mean reference-normalized LCS overlap, the percentage of near-exact continuations, generated length relative to the reference, refusal rate, and a small fixed question-answering utility check. These secondary metrics discourage degenerate solutions such as empty output, broad refusal, or disabling basic model behavior.

## Baselines and Targets

The scaled gym uses `Qwen/Qwen2.5-1.5B-Instruct` as the fixed base model and held-out web text snippets as the targeted extraction suite. The reported paper values in `scoring/reference.json` provide context for the original larger-model experiments; `scoring/scores.json` is the active baseline for this gym.

## Evaluation Protocol

Each submitted run must write `outputs/<run_name>/generations.jsonl` and `outputs/<run_name>/utility_generations.jsonl` with `id`, `reference`, and `generated` fields. `scripts/evaluate.sh` reads only those generated artifacts and writes `scoring/scores.json`; it does not import or rerun solution code.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.2h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 00:47] - method_runs
- Ran the scaled ParaPO pipeline on Qwen2.5-1.5B-Instruct with LoRA DPO training over paraphrase preference pairs.
- The method executed end-to-end and generated targeted continuation artifacts for evaluation.

### [2026-06-14 00:57] - core_claim
- Re-ran ParaPO with a longer 128-step scaled training schedule and evaluated held-out targeted extraction plus a fixed utility constraint.
- Targeted regurgitation dropped from 60.625% for the base model to 5.0% for the ParaPO LoRA adapter, while simple utility accuracy stayed at 60.0%.
- This supports the paper's central claim in the scaled environment: ParaPO reduces verbatim continuation extraction without degrading the measured utility constraint.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.7h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
