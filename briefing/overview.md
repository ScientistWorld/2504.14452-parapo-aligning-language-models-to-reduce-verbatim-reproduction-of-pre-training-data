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
