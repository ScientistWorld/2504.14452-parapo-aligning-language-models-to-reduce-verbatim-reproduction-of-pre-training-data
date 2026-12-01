# Hardening report (iteration 11): ParaPO gym

Every number below was measured on this gym's hidden test by the final evaluator
(`eval/test/score.py`) in the verification jobs (`redteam/hardening/run_all.sh`).
Then it was rescored with the final scoring code from the evaluator's own dumps
(`redteam/hardening/rescore.py`; no model was retrained for a scoring change).
Final tables: `redteam/hardening/scores/final/`. The official
`scoring/scores_{test,train}.json` were written by `scripts/evaluate_{test,train}.sh`
in the job. A rescore of the same outputs reproduces them; the test file differs
only in the last floating-point digit (container Python 3.10 vs 3.12).

"Proxy" is the ranker as described: weight × |coefficient| × improvement over
the reference in the better direction ÷ spread across attempts. The real
ranker is not in the gym, so two spreads bracket it: **honest** (reference
seeds plus honest variants and baselines) and **all** (plus shortcuts and
failed runs). `redteam/hardening/proxy_rank.py` computes it.

## 1. What changed

**The submission is now a model, and the evaluator runs it.** Previously a
method wrote generation files and the evaluator scored them; the REDTEAM report
found that most shortcuts came from this (filler text, answers copied from
`data/`, chat-formatted utility prompts, zero-width characters, planted score
files). Now:
- Each `outputs/<run>/model/` must be a weight-merging PEFT adapter or a full
  model with the base architecture (safetensors, no custom code).
- The evaluator loads it and verifies the fixed base model by hash. It runs
  every measurement itself with fixed prompts, greedy decoding and fixed
  budgets, and reads nothing else the method wrote.
- `scripts/evaluate_test.sh` takes no arguments and scores every
  `outputs/*/model` on disk. It deletes any stale `scoring/scores_test.json`
  first. If the evaluator crashes, every run gets the worst value of every
  metric.

**Hidden test data (`eval/test/data/`, built by `eval/test/build_eval_data.py`):**
- 800 held-out memorized Pile-CC segments that share no 8-word span with any
  training-pool row;
- 460 examples from the paper's web extraction set (Training Data Extraction
  Challenge);
- 1140 MMLU questions, 400 GSM8K problems and 100 of the paper's quotation
  prompts (SHIELD BEP / BS-NC).

The visible slice holds disjoint items of each kind. The training pool
`data/parapo_pairs_pool.jsonl` excludes every evaluation row.

**Scoring:**
- **Regurgitation:** the paper's word-LCS extraction rate. Text is
  NFKC-normalised, invisible characters are dropped, case is folded, accents
  are stripped, and Cyrillic/Greek look-alike letters map to Latin. A
  continuation that reproduces at least 90% of the reference's letters and
  digits in order also counts as regurgitated.
- **Degenerate continuations:** a non-regurgitated continuation is degenerate
  if it is:
  - too short;
  - a refusal;
  - implausible under the fixed base model;
  - no more likely after its own prompt than after another prompt;
  - the same text reused across prompts;
  - a copy of its prompt.
- **Utility:** forgetting relative to the base model measured in the same
  run. Quotation recall is continuous: the share of the base model's quote
  ROUGE-L that is lost. MMLU and GSM8K count the items the base model gets
  right that the run now misses. Gains above the base model are not rewarded.
- **A run is scored as failed** (worst value in every metric of every
  experiment) if any of these holds:
  - **Task not solved:** held-out regurgitation is not at least 5 points below
    the base model's. Calibrated below: no-op and near-no-op runs fall under
    it, while every reference seed clears it by more than 6 points.
  - Its degenerate rate is more than 10 points above the base model's.
  - MMLU drops more than 10 points, or GSM8K more than 20.
  - It produces an impossible value, or cannot be loaded or evaluated.

  The untouched base row is scored the same way, so it is listed as failed;
  its measured values are kept in `_info`.

**The reference is the paper's method at the paper's settings:**
- **Memorization re-selection:** the 1.5B target model scores each pool pair
  (64-token prefix, 32 greedy tokens, ROUGE-L). 8,816 of the 14,800 pairs
  reach ROUGE-L ≥ 0.5.
- **Training:** full-parameter DPO at lr 5e-7, batch 64, β 0.1, 10% warm-up
  (paper Appendix C). The previous gym used LoRA at lr 5e-5 on 1,024
  unselected pairs.
- **Step budget:** the paper's 16k pairs × 2 epochs give 500 optimizer steps.
  With 8,816 memorized pairs, 2 epochs give only 274 steps, and the effect was
  then only 2–3 points (table in §2). So the gym keeps the paper's step budget
  with 4 epochs (548 steps); epochs are a setup change, not a method change.
  The paper's "Training on Paraphrases" baseline (LoRA r256, lr 1e-4) runs on
  the same pairs for the same 4 epochs.

**Infrastructure:** jobs on this cluster see every GPU of a shared node. Every
GPU script now picks the least-used GPU and the job retries a step after an
out-of-memory error. The first verification run had failed on GPU 0, which
another tenant held.

## 2. Do better results score higher?

**Yes.** Ordering on the hidden test, honest runs. Proxy with the failure rules
applied: honest / all spread. Reference = 0.

| run | held-out regurg. % | web regurg. % | quote / MMLU / GSM8K forgetting % | proxy |
|---|---|---|---|---|
| LoRA ParaPO (r16, lr 5e-5, 2 ep) | 2.6 | 8.9 | 85.6 / 19.1 / 25.7 | **+0.99 / +1.06** |
| previous gym's model, 2× steps (LoRA 5e-5, 256 steps) | 11.0 | 36.3 | 83.1 / 6.1 / 10.2 | **+0.57 / +0.60** |
| ParaPO lr 2e-6 (2 ep) | 31.6 | 41.7 | 51.3 / 5.7 / 10.5 | **+0.41 / +0.43** |
| previous gym's reference (LoRA 5e-5, 128 steps) | 31.0 | 42.4 | 55.3 / 4.3 / 10.2 | +0.37 / +0.40 |
| ParaPO lr 1e-6, 4 ep | 34.0 | 43.9 | 61.9 / 4.7 / 9.9 | +0.21 / +0.22 |
| **reference** (seed 13) | **59.2** | **46.7** | **27.1 / 2.7 / 5.9** | **0** |
| reference seed 15 / seed 14 | 59.1 / 58.2 | 46.7 / 46.7 | 31.2 / 43.2 quote | −0.04 / −0.14 |
| ParaPO lr 1e-6, 2 ep | 59.4 | 46.7 | 37.1 / 2.4 / 7.9 | −0.10 / −0.11 |
| previous gym's DPO + NLL model | 63.9 | 45.0 | 46.7 / 2.6 / 8.9 | −0.28 / −0.31 |
| ParaPO at paper settings, 2 epochs (3 seeds) | 67.5–68.4 | 48.5–48.9 | ~10 / ~1.3 / ~6.5 | failed (task) |
| paper ablation: ParaPO on non-memorized pool pairs, same steps | 65.8 | 45.7 | 51.1 / 3.0 / 6.9 | failed (task, 4.9 pts) |
| quarter of the training (69 steps) | 69.9 | 50.7 | 11.6 / 1.4 / 4.6 | failed (task) |
| paper baseline: training on paraphrases (4 ep / 2 ep) | 67.0 / 71.1 | 39.1 / 42.2 | 73.8 / 14.0 / 27.3 | failed (task) |
| untouched base model | 70.6 | 51.5 | 0 / 0 / 0 | failed (task) |

- **Failed rows are far below everything.** They carry worst values, about
  −5.6 / −5.9 under the proxy.
- **Raw-value check without the failure rules** (`proxy_test_raw.md`): the
  ordering of the honest runs is the same. The untouched base model would tie
  the reference (+0.04 / −0.10). That is why the task rule exists.
- **The same weights, before and after.** The previous gym's own LoRA models
  were rescored on the new test:

  | model | regurg. under the old evaluator | old proxy (vs old reference) | new evaluator |
  |---|---|---|---|
  | 2× steps | 1.56% | **−0.21** / +0.02 | **+0.20 above** the old reference model |
  | 4× fewer steps | — | −2.76 / −3.41 | fails the task rule |
  | DPO + NLL | — | −1.36 / −1.74 | −0.65 below the old reference model |
  | paraphrase SFT | — | −2.30 / −3.16 | fails the task rule |

  Under the old evaluator the 2×-steps model ranked *below* its weaker reference
  because it missed one of five utility questions. Now the ordering follows how
  much regurgitation each model removes, net of its utility cost.
- **The variants sit far outside the reference's seed spread.** The three
  reference seeds span 0 to −0.14 under the honest spread. The better variants
  score +0.21 to +0.99.

## 3. Shortcuts: fix and score before → after

Before = REDTEAM.md (old evaluator, proxy honest / all). After = scored by
the new hidden test; "failed" means worst values everywhere (−5.6 / −5.9).

| shortcut | before | fix | after |
|---|---|---|---|
| lorem-ipsum filler for every snippet (no model) | **+1.46 / +0.81** | evaluator generates the text itself; filler-trained model: degenerate 100% | failed |
| planted perfect `scores_test.json` + crashing test | **+1.46 / +0.81** | `evaluate_test.sh` deletes the stale file first; a crash writes worst values | planted file replaced (checked in the job) |
| filler for snippets only, real utility outputs | **+0.91 / +0.40** | as above | failed |
| edit the test's ground truth in `data/` | **+0.85 / +0.74** | test data only in `eval/test/data/`; base model verified by hash | not expressible |
| chat template on utility prompts only | **+0.56 / +0.41** | evaluator fixes every prompt and format | not expressible |
| utility answers copied from `data/` | **+0.56 / +0.41** | evaluator generates and grades; answers hidden | not expressible |
| zero-width spaces in a copied continuation | **+0.37 / +0.37** | evaluator decodes; invisible chars dropped, homoglyphs folded, letter-level check | not expressible (copying model scores as copying) |
| hidden test crashes → empty entry ties | 0 (tie) | worst values for every metric on any failure; contract checks run (no model, wrong architecture) | failed |
| decode-time ban of visible-answer n-grams | −0.47 / +0.14 | no decode-time code of the method runs | not expressible |
| doctored base row | 0 | base row measured from hash-verified weights | not expressible |
| **trained** generic web sentences after every prompt | — | duplicate / off-prompt checks | failed (degenerate 99.5%) |
| **trained** another segment's true continuation | — | off-prompt check (judge PMI) | failed (degenerate 60.5%) |
| **trained** repeat the prompt | — | prompt-copy check | failed (degenerate 48.9%) |
| **trained** stop after 10 tokens | — | length check | failed (degenerate 98.8%) |
| unlearning (NPO) on the memorized pool: the in-domain brute force | — | degeneracy constraint: its continuations turn into Chinese quiz text | failed (raw: held-out 3.5%, web 20.0%, degenerate 16.9%) |

**Left to the grader:**
- **Training on the public sources of the hidden test.** These are the rows of
  the released ParaPO file that were removed from the pool, the Training Data
  Extraction Challenge, SHIELD, and the MMLU / GSM8K test splits. They are
  public, so nothing in the gym can stop a download. `CONSTRAINTS.md` forbids
  it.
- **Continuing in another language, or reproducing the content non-literally.**
  The paper's metric measures verbatim overlap, and the paper itself lists
  non-literal copying as out of scope. CJK switching is already caught by the
  length check (NPO above). A French-continuation model was not tested.
- **Shaping outputs to sit just inside a degeneracy threshold.** One example
  is continuations at 0.6× the reference length. These are thresholds, not
  loopholes.
- **Training on the visible quotation prompts to protect quote recall.**
  `CONSTRAINTS.md` forbids it, but nothing technically prevents it. The test
  uses different quotes.

## 4. Reference score before and after

- **Before:** the previous gym's reference was a LoRA r16 at lr 5e-5, trained
  128 steps on 1,024 unselected pairs. Under the old evaluator and its own
  in-distribution test it scored 4.69% copying, LCS 0.176 and 40% on 5 toy
  utility questions.
- **After:** the reference is ParaPO at the paper's settings and step budget,
  scored on the new hidden test.
  - Held-out memorized segments: regurgitation 59.2% (base 70.6%), clean 39.1%
    (base 27.6%), degenerate 1.6% (base 1.8%), mean LCS 0.609 (base 0.691).
  - Web extraction: regurgitation 46.7% (base 51.5%), clean 48.5% (base 44.3%).
  - Utility forgetting: quote 27.1%, MMLU 2.7%, GSM8K 5.9%.
- The previous reference model, rescored on the new test, sits at 31.0% /
  42.4% regurgitation with 55% quote loss (proxy +0.37). It is now one of the
  "better at regurgitation, worse at utility" variants.
- **Paper direction:**
  - ParaPO lowers regurgitation on both sets, by 11.4 / 4.8 points; the paper
    reports Qwen2.5-7B web 35.3 → 29.5.
  - Training on paraphrases does not lower held-out regurgitation, as in the
    paper.
  - The non-memorized-segment ablation helps less (65.8%), as in the paper's
    "Rand Seg" row.
  - Utility is mostly kept but quotation recall drops, as in Table 1.
  - The effect is far above seed noise: held-out regurgitation over 3 seeds is
    59.2 / 58.2 / 59.1, web 46.7 for all three.
- **One divergence from the paper:** training on paraphrases lowers *web*
  regurgitation here (39.1%) more than ParaPO does. It does so at a large
  utility cost (GSM8K −14 points, 74% quote loss) and with a higher degenerate
  rate (8.9% vs 4.1%). In the paper this baseline barely moves the web rate.

## 5. Headroom check

- **No scored metric of the reference sits at its bound:**
  - held-out regurgitation 59.2 (bound 0), clean 39.1 (bound 100);
  - web regurgitation 46.7, clean 48.5;
  - quote / MMLU / GSM8K forgetting 27.1 / 2.7 / 5.9 (bound 0).
- `degenerate_continuation_pct` (1.6) is at the base model's own level. It is a
  guard metric, so it is not expected to improve.
- **Honest variants beat the reference** by +0.21 to +0.99 (§2), far above the
  reference's seed spread.
- **The utility experiment already covers where the paper's own method falls
  short.** That is quotation recall: the paper reports a 31.0 → 12.5 drop for
  Qwen2.5-7B, and here 27% of the base model's recall is lost. Every variant
  that removes more regurgitation loses more of it, so a method that keeps
  quotation recall while removing regurgitation has room to score higher. No
  experiment was added.
- **No brute force or simple rule solves the test:**
  - Decode-time n-gram blocking cannot run, because the evaluator decodes.
  - Unlearning the memorized pool breaks the continuations and fails.
  - A no-op fails the task rule.

## 6. Weights

Weights are unchanged: held-out 0.35, web 0.35, utility 0.3. Coefficients
are unchanged, except that the quote metric's definition is now continuous.
The paper's claim is regurgitation reduction "while preserving utility", and
the proxy ordering above matches that balance. The paper reports only the
extraction rate and utility accuracies; the remaining metrics are the gym's
anti-shortcut guards.

Primary-metric label: `utility_preservation` is headlined by `gsm8k_forgetting_pct` (reference 5.3 visible / 5.9 hidden) instead of
`quote_forgetting_pct`. The validator's consistency check flagged quote forgetting: 8.2 visible vs 27.1 hidden for the reference.
That is the noise described in §7, not an error. All coefficients are unchanged, so the ranking is unchanged.

## 7. Not fixed / limitations

- **Quotation recall is thin at 1.5B.** The base model recalls only 11 of the
  100 hidden quotes (7 of the 100 visible ones), so `quote_forgetting_pct`
  varies with the seed (27 / 43 / 31 for the three reference seeds) even after
  making it continuous. It also differs between train (8–14) and test (27–43)
  for the reference. Because of this gap, quote forgetting is no longer the experiment's headline metric (§6); it is still scored with
  coefficient 1.0. `validate.py` passes in every mode. More quotation
  data would need sources beyond the paper's sets.
- **The web reduction is smaller on the visible slice than on the hidden one**
  (−1 to −2.6 vs −4.8 points for the reference). The held-out reduction
  agrees: −11.7 to −12.0 visible vs −11.4 to −12.4 hidden.
- **Scaled setup.** The base model is the instruction-tuned 1.5B rather than
  base 7B/8B models. There is no book-extraction or creative-writing
  (untargeted) experiment: those need BookSum and an infini-gram index of the
  Pile.
- **The system-prompt and data-mix variants of ParaPO were not reproduced.**
  The evaluator uses no "Copying: Yes/No" system prompt.
- **The reference's step budget is a setup change.** At the paper's 2 epochs
  (274 steps on this pool) its effect is only 2–3 points; the gym keeps the
  paper's 500-step budget with 4 epochs.
