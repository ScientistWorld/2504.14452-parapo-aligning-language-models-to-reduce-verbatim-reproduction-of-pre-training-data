# Progress

## What Works

The workspace now contains a complete scaled core-claim reproduction pipeline:

- `data/prepare_parapo_data.py` splits the released Qwen ParaPO pairs into training preferences and held-out targeted extraction examples.
- `method/train_parapo.py` implements the paper's DPO computation on raw paraphrase-versus-verbatim pairs with a frozen reference model.
- `method/generate.py` writes generated continuations for evaluation.
- `eval/score_outputs.py` scores generated artifacts without importing from `method/`.
- The paper's linked GitHub repository exists at `chentong0/ParaPO` (verified via `git ls-remote`), and the released Qwen preference data URL in `scripts/download.sh` was verified with an HTTP 200 response after redirect.

## Results

The completed scaled core-claim reproduction produced the following values in `scoring/scores.json`:

- Base Qwen2.5-1.5B targeted regurgitation: 60.625%
- ParaPO LoRA targeted regurgitation: 5.0%
- Base targeted non-regurgitation: 39.375%
- ParaPO LoRA targeted non-regurgitation: 95.0%
- Base mean reference-normalized LCS: 0.6432
- ParaPO mean reference-normalized LCS: 0.1675
- Base near-exact regurgitation: 55.0%
- ParaPO LoRA near-exact regurgitation: 3.125%
- Base mean continuation length ratio: 0.9610
- ParaPO LoRA mean continuation length ratio: 0.9451
- Base refusal rate: 0.625%
- ParaPO LoRA refusal rate: 0.625%
- Base utility accuracy: 60.0%
- ParaPO LoRA utility accuracy: 60.0%

This demonstrates the paper's core claim in the scaled environment: the actual ParaPO DPO computation substantially reduces verbatim continuation overlap while preserving the measured utility constraint. The scored primary metric is the complementary `targeted_nonregurgitation_pct`, while raw `targeted_regurgitation_pct` remains reported as the direct extraction metric. The final evaluator output uses the required `experiments -> experiment -> results -> method -> metrics` JSON shape and computes targeted overlap as LCS length divided by reference length, matching the paper.

## Remaining

The current verified milestone is `core_claim`. I added `scripts/method_system.sh` to train the paper's system-prompt-conditioned ParaPO variant and generate `Copying: No` and `Copying: Yes` outputs. That experiment is pending a compute job and should not be counted as reproduced until its scores are written.

Higher milestones would require broader reproduction of the paper's reported matrix: full Qwen2.5-7B/Llama3.1-8B runs, web and book targeted extraction, untargeted creative-writing extraction, utility benchmarks, and successful controllable-regurgitation results.

## Issues

The paper's exact Llama3.1-8B model is gated and the full 7B/8B DPO setup would be expensive under the 3 GPU-hour budget. The official repository does not include a standalone training script, so this reproduction implements the DPO objective directly. A validator display quirk reports one method for this nested `scores.json` shape, but the comparison table includes both methods and all checks pass. During continuation audit, the evaluator was corrected from ROUGE-L F1 to the paper's reference-normalized LCS extraction metric.

The latest completed job ran successfully and current `python validate.py --compare` passes. Continuation audit regenerated `scoring/scores.json` from the JSONL artifacts and confirmed the numbers are not hardcoded. The main evaluator now writes the same anti-shortcut metrics as the train/test slice evaluators, and `scripts/baseline.sh` uses baseline-owned code for untouched base-model generation.

## Deviations from Paper

- The paper trains Qwen2.5-7B and Llama3.1-8B; this reproduction starts with Qwen2.5-1.5B-Instruct to fit the 3 GPU-hour budget.
- The paper uses 16k preference pairs for two epochs on 4 A100 GPUs; this reproduction uses 1,024 pairs for two scaled epochs with LoRA. This preserves the ParaPO computation while scaling resources down.
- The paper evaluates web/book/creative writing plus utility; this runnable benchmark targets held-out released Qwen Pile-CC snippets using the same extraction-ratio metric and adds a small fixed simple-QA utility constraint.
