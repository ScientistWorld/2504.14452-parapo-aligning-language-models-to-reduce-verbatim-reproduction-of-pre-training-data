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
