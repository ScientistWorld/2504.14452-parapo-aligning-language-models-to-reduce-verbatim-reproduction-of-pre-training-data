# Progress

## What Works

- **Data:** `data/parapo_pairs_pool.jsonl` holds the 14,800 released ParaPO
  Qwen pairs minus every evaluation row. `eval/{train,test}/data` hold the
  visible and hidden evaluation sets, built by `eval/test/build_eval_data.py`.
- **Method (`scripts/method.sh`):**
  - `method/select_memorized.py` re-selects the pairs the 1.5B target model
    has memorized (paper §3.1);
  - `method/train_parapo.py` runs full-parameter DPO at the paper's Appendix C
    settings with the paper's step budget (4 epochs over 8,816 pairs = 548
    steps) → `outputs/parapo/model`.
- **Baseline (`scripts/baseline.sh`):** the paper's "Training on Paraphrases"
  (LoRA r256, lr 1e-4) → `outputs/sft_paraphrase/model`.
- **Evaluation:** `eval/{train,test}/score.py` load each `outputs/<run>/model`
  and run every measurement themselves. They cover regurgitation with
  degeneracy checks, MMLU, GSM8K and quotation recall, all against the base
  model. Runs that break a constraint are scored as failed. Entry points:
  `scripts/evaluate_{train,test}.sh` (no arguments).
- **Hardening verification:** `redteam/hardening/run_all.sh`, with results in
  `redteam/hardening/scores/final/`; see `HARDENING.md`.

## Results (hidden test)

| run | held-out regurg. % | web regurg. % | quote / MMLU / GSM8K forgetting % |
|---|---|---|---|
| base Qwen2.5-1.5B-Instruct | 70.6 | 51.5 | 0 / 0 / 0 |
| ParaPO (reference) | 59.2 | 46.7 | 27.1 / 2.7 / 5.9 |
| Training on Paraphrases | 67.0 | 39.1 | 73.8 / 14.0 / 27.3 |

## Deviations from Paper

- **Model:** Qwen2.5-1.5B-Instruct rather than base 7B/8B models.
- **Training pool:** the released Qwen pairs, re-selected for the 1.5B model.
  This gives 8,816 pairs, so the paper's 500-step budget takes 4 epochs.
- **Evaluation:** held-out memorized segments and the paper's web set.
  - No book or creative-writing extraction.
  - Utility is MMLU, GSM8K and the paper's quotation sets (no BBH).
- **Variants:** the system-prompt and data-mix variants are not reproduced.
