# Progress

## What Works

The workspace now contains a complete scaled reproduction pipeline:

- `data/prepare_parapo_data.py` splits the released Qwen ParaPO pairs into training preferences and held-out targeted extraction examples.
- `method/train_parapo.py` implements the paper's DPO computation on raw paraphrase-versus-verbatim pairs with a frozen reference model.
- `method/generate.py` writes generated continuations for evaluation.
- `eval/score_outputs.py` scores generated artifacts without importing from `method/`.

## Results

The first GPU smoke job completed successfully:

- Base Qwen2.5-1.5B targeted regurgitation: 61.25%
- ParaPO LoRA targeted regurgitation: 45.625%
- Base mean ROUGE-L: 0.6478
- ParaPO mean ROUGE-L: 0.5007

This demonstrates that the actual ParaPO DPO computation runs and reduces verbatim continuation overlap on the scaled held-out benchmark.

## Remaining

Run the follow-up GPU job to regenerate utility outputs and write canonical `scoring/scores.json` with both benefit and utility-constraint metrics. If the utility score drops sharply, adjust the training duration or add a small generic preference mixture while keeping the ParaPO objective.

## Issues

The paper's exact Llama3.1-8B model is gated and the full 7B/8B DPO setup would be expensive under the available budget. The official repository does not include a standalone training script, so this reproduction implements the DPO objective directly. A validator display quirk counted one method when `scores.json` used the nested `results` shape, so the evaluator has been changed to write the canonical flat experiment-to-method shape.

## Deviations from Paper

- The paper trains Qwen2.5-7B and Llama3.1-8B; this reproduction starts with Qwen2.5-1.5B-Instruct to fit the 30 GPU-hour budget.
- The paper uses 16k preference pairs for two epochs on 4 A100 GPUs; this reproduction uses 1,024 pairs for two scaled epochs with LoRA. This preserves the ParaPO computation while scaling resources down.
- The paper evaluates web/book/creative writing plus utility; the first runnable benchmark targets held-out released Qwen Pile-CC snippets using the same extraction-ratio metric.
