# Paper's Method (ParaPO)

## Key Contribution

Paraphrase Preference Optimization (ParaPO) is a post-training method. It
fine-tunes a language model to prefer a paraphrase of a memorized pre-training
segment over the verbatim segment, so that the model stops reproducing
memorized text in ordinary continuations.

## Approach (paper §2–3, Appendix C)

1. **Select memorized segments for the target model.** Prompt the target
   model with the first 64 tokens of each candidate segment, greedily generate
   32 tokens, and score the overlap with the true continuation (ROUGE-L). Keep
   the segments the model reproduces (paper: the top 16k of 1M Pile-CC
   documents).
2. **Paraphrase pairs.** Each memorized segment `x` (rejected) is paired with a
   meaning-preserving paraphrase `y` (chosen), written by Llama3.1-70B-Instruct.
3. **DPO on raw text** with the frozen initial model as reference:
   `-log σ(β [log π(y)/π_ref(y) − log π(x)/π_ref(x)])`, β = 0.1. Full
   fine-tuning, learning rate 5e-7, global batch 64, 2 epochs, linear schedule
   with 10% warm-up, no weight decay, bf16.

Variants in the paper: system-prompt ParaPO for instruction-tuned models
(`Copying: Yes` / `Copying: No`, with chosen and rejected swapped under "Yes"),
a mix with generic preference data to keep utility, and LoRA fine-tuning
(§5.3: more reduction at the same hyperparameters).

## This gym's reference implementation

- `scripts/method.sh` runs `method/select_memorized.py` and then
  `method/train_parapo.py`, writing `outputs/parapo/model`.
- Step 1 rescores the 14,800 released pairs in `data/parapo_pairs_pool.jsonl`
  (chosen as memorized by Qwen2.5-7B) for the actual target model,
  Qwen2.5-1.5B-Instruct. Training keeps every pair with ROUGE-L ≥ 0.5.
- Step 3 uses the paper's Appendix C settings: full fine-tuning, lr 5e-7,
  batch 64, 10% warm-up, β = 0.1, seed 13. The paper's 16k pairs × 2 epochs
  give 500 optimizer steps. The 1.5B model has memorized only 8,816 pool
  pairs, so the gym keeps that step budget with 4 epochs (548 steps).
- Paper baseline "Training on Paraphrases" (Appendix D):
  `scripts/baseline.sh`, next-token training on the chosen paraphrases only,
  LoRA rank 256, lr 1e-4, on the same pairs for the same 4 epochs →
  `outputs/sft_paraphrase/model`.

## Main Claims

ParaPO reduces targeted regurgitation (web, book) and untargeted
regurgitation (creative writing) more than unlearning or training on
paraphrases. Utility (MMLU, GSM8K, BBH) is mostly kept, but quotation recall
drops sharply (Qwen2.5-7B: 31.0 → 12.5; Llama3.1-8B: 26.5 → 1.5). The
system-prompt variant addresses that drop.
