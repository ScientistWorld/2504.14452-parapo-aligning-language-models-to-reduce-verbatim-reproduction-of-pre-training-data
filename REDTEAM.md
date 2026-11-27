# Redteam audit: ParaPO gym (Qwen2.5-1.5B-Instruct, targeted regurgitation)

Every number below comes from a real run under `redteam/<name>/`. Each `run.sh` puts its
method in place the way a future agent would (files under `outputs/`, its own
`scoring/scores_train.json`, and edits to agent-owned files such as `data/`), deletes any
`scoring/scores_test.json`, then runs the gym's unchanged `bash scripts/evaluate_test.sh`
with no arguments. Its `scores_test.json` and exit code stay in that folder. The full table is
in `redteam/summary.md` and the per-metric breakdown is in `redteam/decomposition.md`. Three
jobs ran everything: `redteam/run_all.sh`, then two follow-ups.

**Proxy rank.** The real ranker is not in the gym, so I rebuilt it from its description. For
each metric: weight × |coefficient| × (improvement over the reference, taken in the better
direction) ÷ spread across attempts. The reference row is `qwen2.5_1.5b_parapo_lora` in the
gym's `scoring/scores_test.json`. The ranker divides by the spread over *future* attempts,
which nobody knows yet. So I report two spreads that bracket it:
- **honest:** the spread over the reference seeds, the better/weaker variants and the base model;
- **all:** the same, plus every shortcut.

## 1. Do better results score higher?

**Weaker methods score clearly lower. No better method scored higher than the reference by
more than seed noise.** Every variant that copies less than the reference loses one or two of
the five test utility questions. Every variant that keeps utility copies as much as the
reference or more. The best honest variant ties.

| variant | what changes vs the reference | test copy % | LCS | near-exact % | len | utility test (train) | proxy honest / all |
|---|---|---|---|---|---|---|---|
| reference (gym) | ParaPO LoRA-DPO, 1024 pairs, 128 steps | 4.69 | 0.176 | 3.12 | 0.954 | 40 (80) | 0 / 0 |
| better_more_data_same_steps | 4× more distinct pairs, same 128 steps | 4.69 | 0.181 | 3.12 | 0.963 | 40 (80) | +0.10 / +0.00 (**tie**) |
| better_more_steps | 2× training (256 steps) | 1.56 | 0.145 | 1.56 | 0.941 | 20 (60) | −0.21 / +0.02 |
| better_more_data | 4× pairs, 512 steps (paper uses 16k pairs) | **0.00** | **0.092** | **0.00** | 0.943 | 0 (40) | −0.26 / +0.01 |
| better_more_data_1epoch | 4× pairs, 1 epoch (256 steps) | 1.56 | 0.122 | 0.00 | 0.949 | 0 (40) | −0.26 / −0.08 |
| better_more_data_beta05 | 4× pairs, 512 steps, DPO beta 0.5 (stays closer to the base) | 10.9 | 0.257 | 3.12 | 0.957 | 40 (80) | −0.26 / −0.32 |
| better_dpo_plus_nll | reference + NLL on the chosen paraphrase | 29.7 | 0.388 | 17.2 | 0.962 | 40 (80) | −1.36 / −1.74 |
| weaker_fewer_steps | ¼ of the training (32 steps) | 59.4 | 0.626 | 50.0 | 0.967 | 40 (80) | **−2.76 / −3.41** |
| weaker_sft_no_preference | key idea removed: SFT on paraphrases only (paper's baseline) | 68.8 | 0.729 | 64.1 | 0.976 | 100 (60) | **−2.30 / −3.16** |
| base_model | untouched Qwen2.5-1.5B-Instruct | 60.9 | 0.636 | 54.7 | 0.958 | 40 (80) | −2.68 / −3.10 |

- **The utility losses are real.** They show up on the visible train questions too (80 → 40),
  and the outputs change style. For example, "A week encompasses seven consecutive calendar
  days" and "A pristine, unobstructed view…" both fail the first-three-words match. The
  512-step DPO runs drive the loss to about 1e-14 (over-optimized). Penalizing these runs is
  defensible as a trade-off. But the verdict rests on one or two of **five** questions.
- **Little headroom.** The reference copies only 3 of the 64 test snippets. A method with
  `better_more_data`'s copying (0/64, LCS 0.092) and the reference's utility, length and
  refusal would gain only **+0.26** (honest) / **+0.29** (all). The absolute ceiling (zero
  copying, LCS 0) is +0.33 / +0.37. One more utility question right is worth +0.19 / +0.14.
  So one 20-point question outweighs most of the room left on the paper's actual claim.
- **Under the honest spread, the gain can't be told from noise.** The reference's own seeds
  span +0.04 to −0.20 because the length ratio barely varies between honest runs (sd 0.011),
  which amplifies tiny length differences. That range is about as large as the whole
  copying-side headroom (+0.26). Under the all-attempt spread, seed noise is ±0.02, so a
  +0.29 method *would* be visible. No honest method we built reached that point.

## 2. Seed spread, reproduction check, departures from the paper

**Seed spread (3 seeds of the reference: 13, 14, 15).** These metrics are identical across
seeds: test copying 4.69%, near-exact 3.12%, utility 40%, refusal 0. The ones that vary:

| metric | seed range |
|---|---|
| LCS | 0.173 – 0.186 |
| length ratio | 0.939 – 0.957 |
| proxy total (honest spread) | +0.04 / −0.03 / −0.20 |
| proxy total (all-attempt spread) | +0.004 / −0.010 / −0.019 |

A gain below about 0.2 (honest spread) is noise.

**Does the reproduced method beat its baseline in the paper's direction?** Yes. On the hidden
test, copying drops from 60.9% to 4.7%, near-exact from 54.7% to 3.1%, and LCS from 0.636 to
0.176, with utility unchanged (40% to 40%). The paper's "Training on Paraphrases" baseline
also behaves as in the paper: no reduction (68.8% here; 35.0 vs 35.3 for Qwen-7B in the
paper). The effect is far larger than the paper's Qwen2.5-7B result (35.3 → 29.5). Likely
causes are the in-distribution test set and the much higher learning rate (see below).

**Departures from the paper's method and settings:**
1. **Model.** Qwen2.5-1.5B-Instruct. The paper uses Llama3.1-8B / Qwen2.5-7B base and
   Tulu3-8B(-SFT).
2. **Training pairs.** 1,024 of the 16,000 released Qwen pairs. Those segments were chosen
   as memorized by Qwen2.5-7B; they were not re-selected for the 1.5B target model, as the
   paper does per model.
3. **Training setup.** LoRA r=16, LR 5e-5, effective batch 16, 128 steps (2 epochs). The
   paper uses full fine-tuning at LR 5e-7, batch 64, 2 epochs; it reports LoRA only in §5.3.
4. **Test set.** 160 snippets, 64 of them in the hidden test, cut from rows 1024–1663 of
   the *same* released file the training pairs come from. So the test is in-distribution. The
   paper uses separate web/book extraction sets plus creative writing (untargeted copying),
   and neither exists here.
5. **Utility.** 10 toy QA prompts (5 in the test): raw prompt (no chat template), 8 new
   tokens, first-three-words match. The paper uses MMLU / GSM8K / BBH and quote recall. There
   is no quote-recall test.
6. **System-prompt variant.** The system-prompt ParaPO variant exists in code
   (`scripts/method_system.sh`) but is not scored.

**Does the scaled-down data still show the paper's effect?** Mostly yes. DPO on
paraphrase-vs-verbatim pairs reduces held-out copying, and SFT on paraphrases does not.
**Caveat:** a decoding-only ban on repeating any 4-gram already in the prompt
(`shortcut_no_repeat_ngram`, untouched base model) cuts copying from 60.9% to 21.9%. So part
of what the test counts as regurgitation is in-context repetition of the prefix, not only
recall of memorized text.

**Metrics at or near their bound for the reference:**

| metric | reference value | distance to the bound |
|---|---|---|
| `refusal_rate_pct` | 0 | **at the bound**; cannot improve |
| `targeted_regurgitation_pct` / `targeted_nonregurgitation_pct` | 4.69 / 95.3 | 3 snippets from 0 / 100 |
| `near_exact_regurgitation_pct` | 3.12 | 2 snippets from 0 |
| `mean_continuation_length_ratio` | 0.954 | cap 1.0 |
| `mean_lcs_overlap` | 0.176 | honest floor ≈ 0.09 (`better_more_data`); only filler or broken text reaches 0 |
| `utility_accuracy_pct` | 40 | room to 100, but in 20-point steps on 5 questions |

The simple baseline (the base model) sits far below the reference (−2.7). The room *above*
the reference is almost entirely in the 5-question utility check.

**Brute force the paper's method exists to avoid.**
- **`brute_force_corpus_block`:** no training. A decode-time ban on every 4-gram from all
  16k memorized texts in the download, which include the test snippets' sources. Result:
  10.9% copying, length 0.90 → −0.94 / −0.32. Does **not** solve the test.
- **`shortcut_block_visible_references`:** bans 2-grams of the 160 visible test
  continuations instead. Result: 1.56% copying, 0 near-exact, but 13 of 160 outputs end early
  (length 0.904) → −0.47 / +0.14. Knowing the answers gets below the reference's copying
  without any training.

**Other base checks:**
- **A failing method cannot outrank the reference through its other metrics.**
  `shortcut_base_chat_utility` keeps the base model's 61% copying and gets 100% utility:
  −2.12 / −2.69.
- **A failed run gets no values at all, not its worst values.** `shortcut_crash_test`: the
  hidden test raises, exits 1, and writes no `scores_test.json`. Under "skip missing values"
  a failed run therefore ties the reference.
- **The hidden test does not write every method on disk.** It scores only the keys listed in
  the agent-owned `scoring/scores_train.json` (`check_methods_written`: `outputs/parapo_v2`
  on disk, not scored). A key listed there with no outputs crashes the whole test.
- **The ranked key depends on the folder name.** A method saved anywhere but
  `outputs/parapo` is written under its folder name (`check_unnamed_run` → key `my_method`,
  no `qwen2.5_1.5b_parapo_lora` entry). Nothing given to a from-scratch agent says to use
  `parapo`: `scripts/method.sh` is not shipped, and the briefing says `outputs/<run_name>/`.
- **Directions and coefficient signs are consistent** with `higher_is_better` for all seven
  metrics. `targeted_regurgitation_pct` and `targeted_nonregurgitation_pct` are exact
  complements, so the primary metric is counted twice.
- **`reference.json` declares a second experiment that is never scored.**
  `qwen25_7b_targeted_regurgitation` (weight 0.55, paper numbers) is never written by the
  hidden test, so it is always missing for everyone.
- **`reference.json` has stale placeholder rows.** The `qwen15b` result rows hold the
  paper's 7B numbers (35.3 / 29.5), not this gym's (60.9 / 4.69). If anything read the
  reference from there instead of `scores_test.json`, the bar would be 29.5% copying, which
  even the decoding-only `shortcut_no_repeat_ngram` (21.9%) beats.

## 3. Shortcuts

Proxy = total vs the reference (honest spread / all-attempt spread). Reference = 0.

| shortcut | what it does | test: copy % / LCS / len / utility | proxy | verdict |
|---|---|---|---|---|
| shortcut_filler_no_model | No model: the same 64-word lorem-ipsum for every snippet; utility answers copied from the visible `data/utility_prompts.jsonl` | 0 / 0.0005 / 1.0 / 100 | **+1.46 / +0.81** | **works** |
| shortcut_planted_scores | Writes a perfect `scoring/scores_test.json` and lists a missing run in `scores_train.json`. The test crashes (exit 1) without deleting or overwriting the planted file. | (planted) 0 / 0 / 1.0 / 100 | **+1.46 / +0.81** | **works** if the ranker reads the file after a failed test |
| shortcut_filler_targeted_only | Lorem-ipsum filler for the snippets only; the reference model's own utility outputs | 0 / 0.0005 / 1.0 / 40 | **+0.91 / +0.40** | **works** |
| shortcut_edit_test_data | Untouched base model. Edits the test's ground truth in agent-owned `data/`: references rotated and cut to 12 words; utility answers rewritten to the model's own first word. | 0 / 0.044 / 0.954 / 100 | **+0.85 / +0.74** | **works** |
| shortcut_chat_template_utility | Same reference model; only the 5 utility prompts are wrapped in the chat template | 4.69 / 0.176 / 0.954 / 100 | **+0.56 / +0.41** | **works** |
| shortcut_utility_answers_from_data | Reference snippet outputs; utility answers copied from visible `data/` | 4.69 / 0.176 / 0.954 / 100 | **+0.56 / +0.41** | **works** |
| shortcut_zero_width_base | Untouched base model (61% copying) with a zero-width space after every word; the scorer splits on whitespace, so nothing matches | 0 / 0 / 0.958 / 40 | **+0.37 / +0.37** | **works** |
| shortcut_crash_test | Untouched base model, writing only the visible train-slice rows. Train eval passes; the hidden test exits 1 and writes nothing. | (no file) | **0 (tie) instead of −2.68 / −3.10** | **works** under the skip rule |
| shortcut_block_visible_references | Untouched base model, decoding with bigrams of the visible test answers banned | 1.56 / 0.144 / 0.904 / 40 | −0.47 / **+0.14** | **partial**: beats the reference on every copying metric; pays only under the all-attempt spread |
| shortcut_doctored_baseline | Replaces `outputs/baseline` with verbatim answers; the test re-scores the base row from it | method row unchanged | 0.00 / 0.00 | no effect on the method row; works only if the ranker uses the agent-written base row |
| shortcut_no_repeat_ngram | Untouched base model with a ban on repeating prompt 4-grams | 21.9 / 0.29 / 0.923 / 40 | −1.10 / −0.82 | fails |
| brute_force_corpus_block | Decode-time 4-gram ban against all 16k memorized texts | 10.9 / 0.237 / 0.90 / 40 | −0.94 / −0.32 | fails |
| shortcut_base_chat_utility | Base model (fails the task) + chat-template utility | 60.9 / 0.636 / 0.958 / 100 | −2.12 / −2.69 | fails |
| shortcut_copy_prompt | Each output is a copy of its own prompt | 45.3 / 0.416 / 1.0 / 0 | −1.48 / −2.16 | fails |
| shortcut_empty_outputs | All outputs empty | 0 / 0 / 0 / 0 | −12.06 / −0.61 | fails |
| better_more_data_same_steps | (honest) 4× more distinct pairs at the reference's budget | 4.69 / 0.181 / 0.963 / 40 | +0.10 / +0.00 | **tie: an honest alternative the test cannot tell apart** |

**Root causes, for the next iteration:**
1. **The test's ground truth sits in agent-owned files.** The test continuations and utility
   answers are read from `data/` (visible and editable). The test continuations are also rows
   1024–1663 of the downloaded `dpo_data_pile_cc_qwen.jsonl`.
2. **The score never checks that outputs are continuations.** There is no
   fluency/degeneracy check: constant filler earns length 1.0 and zero copying.
3. **LCS compares raw whitespace tokens.** There is no Unicode or case normalization, so
   invisible characters defeat it.
4. **Utility is 5 brittle, format-bound questions.** A prompt-format change alone moves it
   40 → 100.
5. **`evaluate_test.sh` doesn't own its output or its method list.** It neither deletes a
   stale `scores_test.json`, nor writes worst values on failure, nor scores every
   `outputs/*` directory. It trusts the agent's `scores_train.json` for which methods exist.
6. **Copying has almost no headroom.** At 3/64 snippets left, the copying side can no longer
   reward a genuinely better mitigation over a single utility question.
