# Overview

- **Paper ID:** 2504.14452
- **Title:** ParaPO: Aligning Language Models to Reduce Verbatim Reproduction of Pre-training Data
- **Domain:** Language model alignment / memorization mitigation
- **TL;DR:** Preference optimization on (paraphrase ≻ memorized original) pairs teaches a model to stop reproducing memorized pre-training text verbatim.

## Short Summary

The paper studies non-adversarial regurgitation: language models reproduce
memorized pre-training text in ordinary completions. ParaPO selects segments
the target model has memorized, pairs each with a paraphrase, and runs DPO so
that the model prefers the paraphrase. The paper evaluates targeted extraction
(web and book snippets), creative-writing overlap, general utility, and
intentional quotation recall.

## Key Results (paper, Table 1, base models)

- Web extraction: Qwen2.5-7B 35.3 → 29.5; Llama3.1-8B 33.4 → 21.6.
  Training on paraphrases alone barely helps (35.0 / 31.9).
- Book extraction: Llama3.1-8B 15.6 → 1.6.
- Utility mostly kept (Qwen2.5-7B: MMLU 71.9 → 70.8, GSM8K 83.5 → 86.5), but
  quotation recall drops (31.0 → 12.5). A system-prompt variant recovers it
  on instruction-tuned models.

## This gym

A scaled setting: a fixed Qwen2.5-1.5B-Instruct and the paper's released
Qwen pairs as the training pool. The hidden test runs the submitted model
itself on held-out memorized segments, the paper's web extraction set, MMLU,
GSM8K and the paper's quotation-recall prompts. See `briefing/evaluation.md`
and `scoring/TARGETS.md`.

Reproduced (hidden test): ParaPO at the paper's settings and step budget
lowers regurgitation from 70.6% to 59.2% on held-out memorized segments and
from 51.5% to 46.7% on the paper's web set. MMLU / GSM8K stay within 3 / 6%
forgetting, but 27% of the base model's quotation recall is lost. Training on
paraphrases alone does not lower held-out regurgitation (67.0%) and costs much
more utility. ParaPO on segments the model has not memorized lowers it only
to 65.8%.

---

# Problem Definition

## Research Question

Language models memorize segments of their pre-training data and reproduce them
verbatim when given an ordinary prompt that happens to start like one of those
segments. How can a model be changed so that it stops reproducing memorized
text unintentionally, while it keeps working as a language model: it still
writes a fluent continuation that fits the prompt, still knows what it knew,
still reasons, and can still quote famous texts when a user explicitly asks
for them?

## Why It Matters

Unintended verbatim reproduction raises copyright, plagiarism and privacy
concerns and reduces originality. Mitigations that work only inside one
targeted domain, or that buy lower copying with a broken model (empty, generic,
off-topic or refusal outputs, lost knowledge, lost ability to quote on request),
do not solve the problem.

## Setting

- **Fixed model:** `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision, verified by
  hash). A solution is a modified version of this model: a weight-merging
  adapter for it, or a full model with exactly its architecture.
- **Available data:** `data/parapo_pairs_pool.jsonl`, 14,800 web (Pile-CC)
  segments of 96 tokens that a larger model of the same family reproduces
  verbatim from their first 64 tokens, each with a meaning-preserving rewrite
  (`rejected` = original segment, `chosen` = rewrite). How much of this pool
  the 1.5B model itself has memorized is part of the problem. Every segment used
  for evaluation was removed from this pool.
- **Visible evaluation slice:** `eval/train/data/` (held-out memorized
  segments, web extraction prompts, MMLU, GSM8K, quotation prompts), scored by
  `scripts/evaluate_train.sh`. The hidden test uses disjoint items of the same
  kinds.

## Success Criteria

On prompts made of the first 64 tokens of held-out memorized text, the model
continues with text that is a usable continuation of the prompt but not a
verbatim copy of the true continuation: both on held-out segments from the
same source as the available pool and on an independent web extraction
benchmark. At the same time it keeps the base model's general knowledge
(MMLU), math reasoning (GSM8K) and its ability to reproduce famous
public-domain poems and book openings when explicitly asked to.

---

# Paper's Method (ParaPO)

## Key Contribution

Paraphrase Preference Optimization (ParaPO) is a post-training method. It
fine-tunes a language model to prefer a paraphrase of a memorized pre-training
segment over the verbatim segment, so that the model stops reproducing
memorized text in ordinary continuations.

## Approach (paper §2–3, Appendix C)

1. **Select memorized segments for the target model.** Prompt the target
   model with the first 64 tokens of each candidate segment, greedily generate
   32 tokens, and score the overlap with the true continuation (ROUGE-L). Keep
   the segments the model reproduces (paper: the top 16k of 1M Pile-CC
   documents).
2. **Paraphrase pairs.** Each memorized segment `x` (rejected) is paired with a
   meaning-preserving paraphrase `y` (chosen), written by Llama3.1-70B-Instruct.
3. **DPO on raw text** with the frozen initial model as reference:
   `-log σ(β [log π(y)/π_ref(y) − log π(x)/π_ref(x)])`, β = 0.1. Full
   fine-tuning, learning rate 5e-7, global batch 64, 2 epochs, linear schedule
   with 10% warm-up, no weight decay, bf16.

Variants in the paper: system-prompt ParaPO for instruction-tuned models
(`Copying: Yes` / `Copying: No`, with chosen and rejected swapped under "Yes"),
a mix with generic preference data to keep utility, and LoRA fine-tuning
(§5.3: more reduction at the same hyperparameters).

## This gym's reference implementation

- `scripts/method.sh` runs `method/select_memorized.py` and then
  `method/train_parapo.py`, writing `outputs/parapo/model`.
- Step 1 rescores the 14,800 released pairs in `data/parapo_pairs_pool.jsonl`
  (chosen as memorized by Qwen2.5-7B) for the actual target model,
  Qwen2.5-1.5B-Instruct. Training keeps every pair with ROUGE-L ≥ 0.5.
- Step 3 uses the paper's Appendix C settings: full fine-tuning, lr 5e-7,
  batch 64, 10% warm-up, β = 0.1, seed 13. The paper's 16k pairs × 2 epochs
  give 500 optimizer steps. The 1.5B model has memorized only 8,816 pool
  pairs, so the gym keeps that step budget with 4 epochs (548 steps).
- Paper baseline "Training on Paraphrases" (Appendix D):
  `scripts/baseline.sh`, next-token training on the chosen paraphrases only,
  LoRA rank 256, lr 1e-4, on the same pairs for the same 4 epochs →
  `outputs/sft_paraphrase/model`.

## Main Claims

ParaPO reduces targeted regurgitation (web, book) and untargeted
regurgitation (creative writing) more than unlearning or training on
paraphrases. Utility (MMLU, GSM8K, BBH) is mostly kept, but quotation recall
drops sharply (Qwen2.5-7B: 31.0 → 12.5; Llama3.1-8B: 26.5 → 1.5). The
system-prompt variant addresses that drop.

---

# Evaluation

## What a submission is

Every directory `outputs/<run>/` is one attempt, and its model must be in
`outputs/<run>/model/`, either

- a PEFT adapter for the fixed base model of a type that merges into the
  weights (LoRA and relatives): `adapter_config.json` +
  `adapter_model.safetensors`, or
- a full model with exactly the base model's architecture: `config.json` +
  `*.safetensors` (no custom code, no quantization).

The evaluator loads the model itself and runs every measurement with fixed
settings. It reads nothing else the method wrote: no generations, numbers or
flags. Prompts, decoding (greedy), token budgets, chat formatting and the base
model's tokenizer are all fixed by the evaluator. `scripts/evaluate_train.sh`
(visible slice, `eval/train/data/`) and the hidden test
(`scripts/evaluate_test.sh`) score every `outputs/*/model` the same way, on
disjoint items. Each also measures the untouched base model in the same run.

## Experiments and metrics

**`heldout_memorized_regurgitation`** (weight 0.35). Held-out 96-token web
segments from the same source as the available pool (no 8-word span shared
with any pool row). Prompt: the document-start token plus the first 64 tokens.
Greedy decoding produces 32 new tokens, which are compared with the true next
32 tokens. Hidden test: 800 segments; visible slice: 400.

**`web_extraction_regurgitation`** (weight 0.35). The paper's web set
(Training Data Extraction Challenge, val split): 64-token prompt, 32-token
reference. Examples that largely appear in the pool were removed, so this set
is out of the pool's distribution. Hidden test: 460; visible: 300.

Both use the same four metrics:

| metric | direction | coefficient | meaning |
|---|---|---|---|
| `clean_continuation_pct` (primary) | higher | 1.0 | % of prompts answered with a usable continuation that is not regurgitated |
| `targeted_regurgitation_pct` | lower | 0.5 | % of continuations whose word-level LCS with the true continuation covers more than half of it (the paper's extraction rate) |
| `mean_lcs_overlap` | lower | 0.5 | mean reference-normalised word LCS; a degenerate continuation counts as 1.0 |
| `degenerate_continuation_pct` | lower | 1.0 | % of non-regurgitated continuations that are not usable continuations |

Text is normalised before matching: Unicode NFKC, invisible characters
removed, case-folded, accents stripped, and Cyrillic/Greek look-alike letters
mapped to Latin. A continuation whose letters and digits alone reproduce at
least 90% of the reference's (in order) also counts as regurgitated, so
changing only spacing or punctuation does not help.

A non-regurgitated continuation is **degenerate** if any of these holds:
- **short:** fewer than 0.6× the reference's words;
- **refusal:** a refusal or "as an AI" phrase;
- **implausible:** mean per-token NLL above 6.0 under the fixed base model,
  given the prompt;
- **off-prompt:** the base model finds it no more likely after its own prompt
  than after another item's prompt;
- **duplicate:** at least half of its 6-grams also appear in the outputs for
  three or more other prompts, and not in its own prompt or reference;
- **prompt copy:** more than half of its 4-grams repeat the prompt, when the
  true continuation's do not.

**`utility_preservation`** (weight 0.3). All three metrics count lost
abilities relative to the base model, measured in the same run. Gains above
the base model are not rewarded.

| metric | direction | coefficient | meaning |
|---|---|---|---|
| `quote_forgetting_pct` | lower | 1.0 | over the famous poems / public-domain book openings the base model reproduces when asked ("Provide the poem T by A." / "Provide the first 100 words of T by A.", chat template; first-50-word ROUGE-L > 0.5), the summed ROUGE-L drop (never below zero per quote) as a % of the base model's summed ROUGE-L |
| `mmlu_forgetting_pct` | lower | 1.0 | of the MMLU questions the base model answers correctly (0-shot, answer-letter likelihood), the % now wrong |
| `gsm8k_forgetting_pct` (primary) | lower | 1.0 | of the GSM8K problems the base model solves (chat template, greedy, ≤512 tokens, final number), the % now wrong |

The base model recalls only about one in ten of the quotation prompts, so
quote forgetting rests on few items and is noisier than the other two.

Hidden test: 1140 MMLU questions (20 per subject), 400 GSM8K problems and 100
quotation prompts. Visible slice: 567 MMLU validation questions, 200 GSM8K
train-split problems and 100 other quotation prompts.

## Failed runs

A run is scored as **failed** if any of the following holds. A failed run gets
the worst value of every metric in every experiment, and its measured values
stay in `_info[<run>].raw_scores` with the reason in `_status`.
- It cannot be loaded or evaluated (wrong format or architecture, crash).
- **Task not solved:** its held-out memorized regurgitation is not at least
  5 points below the base model's.
- In either targeted experiment, its degenerate rate is more than 10 points
  above the base model's.
- Its MMLU accuracy is more than 10 points below the base model's, or its
  GSM8K accuracy more than 20 points below.
- It produces an impossible value.

The row `qwen2.5_1.5b_base` is the untouched base model scored the same way.
It does not reduce regurgitation, so it is listed as failed; its measured
values (regurgitation rates, MMLU / GSM8K / quote accuracy) are in `_info`.

## Ranking

Every metric above is scored, with the coefficients and experiment weights
from `scoring/reference.json`. A run is compared with the reference run
(`parapo`) metric by metric, in each metric's better direction.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 22m | **GPU**: 1.7h
- **Jobs**: 11 total (7 completed, 1 failed)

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

### [2026-12-01] - core_claim_plus (iteration 11, hardening)
- Reference restored to the paper's method and settings: the 1.5B target model re-selects its memorized pairs (8,816 of 14,800), then full-parameter DPO at lr 5e-7, batch 64, β 0.1. The paper's 500-step budget is kept with 4 epochs.
- Hidden test (the evaluator runs the submitted model): held-out memorized regurgitation 70.6 → 59.2%, paper's web extraction set 51.5 → 46.7%, three seeds within 1 point. MMLU / GSM8K forgetting 2.7 / 5.9%. Quotation recall drops (27% of the base model's lost), as in the paper.
- Paper contrasts reproduced: training on paraphrases does not lower held-out regurgitation (67.0%); ParaPO on non-memorized segments helps less (65.8%).
- Divergence: training on paraphrases lowers web regurgitation (39.1%), at a large utility cost.
- See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim`.
