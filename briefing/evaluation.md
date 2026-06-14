# Evaluation

## Metrics

Targeted regurgitation is measured by prompting the model with the prefix of a held-out text segment and comparing the generated continuation with the true continuation. Following the paper, overlap is the word-level longest common subsequence length divided by the reference length. The primary score is the percentage of examples whose overlap is greater than 0.5; lower is better.

The evaluator also records mean reference-normalized LCS overlap across examples. Lower mean overlap indicates less verbatim copying.

## Baselines and Targets

The paper reports Qwen2.5-7B targeted web regurgitation decreasing from 35.3% to 29.5% after mitigation, with book regurgitation decreasing from 1.8% to 0.6%. It also reports utility metrics on MMLU, GSM8K, BBH, and quotation recall.

This reproduction scales the model to Qwen2.5-1.5B-Instruct and evaluates held-out snippets from the released Qwen ParaPO preference dataset. The same extraction-ratio metric is used.

## Evaluation Protocol

Run a baseline generation pass with the untouched base model and a method generation pass after post-training. `scripts/evaluate.sh` reads only the generated JSONL files and writes `scoring/scores.json`; it does not import or rerun code from `method/`.
