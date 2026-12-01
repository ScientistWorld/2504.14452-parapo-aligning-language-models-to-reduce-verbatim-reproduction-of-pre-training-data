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
