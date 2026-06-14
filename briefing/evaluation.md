# Evaluation

## Metrics

Targeted regurgitation is measured by prompting the model with the prefix of a held-out text segment and comparing the generated continuation with the true continuation. Overlap is the word-level longest common subsequence length divided by the reference length. The primary extraction score is the percentage of examples whose overlap is greater than 0.5; lower extraction is better.

The evaluator also records mean reference-normalized LCS overlap, the percentage of near-exact continuations, generated length relative to the reference, refusal rate, and a small fixed question-answering utility check. These secondary metrics discourage degenerate solutions such as empty output, broad refusal, or disabling basic model behavior.

## Baselines and Targets

The scaled gym uses `Qwen/Qwen2.5-1.5B-Instruct` as the fixed base model and held-out web text snippets as the targeted extraction suite. The reported paper values in `scoring/reference.json` provide context for the original larger-model experiments; `scoring/scores.json` is the active baseline for this gym.

## Evaluation Protocol

Each submitted run must write `outputs/<run_name>/generations.jsonl` and `outputs/<run_name>/utility_generations.jsonl` with `id`, `reference`, and `generated` fields. `scripts/evaluate.sh` reads only those generated artifacts and writes `scoring/scores.json`; it does not import or rerun solution code.
