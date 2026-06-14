# Progress

## What Works

The workspace now contains a complete scaled reproduction pipeline:

- `data/prepare_parapo_data.py` splits the released Qwen ParaPO pairs into training preferences and held-out targeted extraction examples.
- `method/train_parapo.py` implements the paper's DPO computation on raw paraphrase-versus-verbatim pairs with a frozen reference model.
- `method/generate.py` writes generated continuations for evaluation.
- `eval/score_outputs.py` scores generated artifacts without importing from `method/`.

## Results

No GPU job has completed yet, so `scoring/scores.json` has not been produced.

## Remaining

Run the first GPU job to verify end-to-end baseline generation, ParaPO training, method generation, and scoring. If the targeted regurgitation baseline is too low to be meaningful or ParaPO does not reduce it, iterate on model scale, train size, or training duration while keeping the same algorithm.

## Issues

The paper's exact Llama3.1-8B model is gated and the full 7B/8B DPO setup would be expensive under the available budget. The official repository does not include a standalone training script, so this reproduction implements the DPO objective directly.

## Deviations from Paper

- The paper trains Qwen2.5-7B and Llama3.1-8B; this reproduction starts with Qwen2.5-1.5B-Instruct to fit the 30 GPU-hour budget.
- The paper uses 16k preference pairs for two epochs on 4 A100 GPUs; this reproduction initially uses 1,024 pairs and 80 optimizer steps with LoRA. This preserves the ParaPO computation while scaling resources down.
- The paper evaluates web/book/creative writing plus utility; the first runnable benchmark targets held-out released Qwen Pile-CC snippets using the same extraction-ratio metric.
