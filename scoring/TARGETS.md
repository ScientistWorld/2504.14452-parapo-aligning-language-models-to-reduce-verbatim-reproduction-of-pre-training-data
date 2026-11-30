# Evaluation Targets

The reference row is `parapo`: the paper's method at the paper's settings, on
the fixed Qwen2.5-1.5B-Instruct. Its hidden-test values are in
`scoring/scores_test.json`; the visible-slice values are in
`scoring/scores_train.json`. A better method beats it on the weighted,
direction-aware sum of all metrics below.

## Primary: heldout_memorized_regurgitation (weight 0.35)

- **Primary metric:** `clean_continuation_pct` (higher is better, coefficient 1.0)
- **Benefit metrics:** `targeted_regurgitation_pct` (lower, 0.5), `mean_lcs_overlap` (lower, 0.5)
- **Anti-shortcut metric:** `degenerate_continuation_pct` (lower, 1.0)
- **Task constraint:** held-out regurgitation must be at least 5 points below
  the base model's, and the degenerate rate at most 10 points above it.
  Otherwise the run is scored as failed.

## Generalization: web_extraction_regurgitation (weight 0.35)

- Same metrics and coefficients as above, on the paper's web extraction set
  (out of the training pool's distribution).
- **Constraint:** degenerate rate at most 10 points above the base model's.

## Constraint: utility_preservation (weight 0.3)

- **Primary metric:** `quote_forgetting_pct` (lower, 1.0). This is where the
  paper's own method falls short (its quotation recall drops sharply), so it
  holds the headroom.
- `mmlu_forgetting_pct` (lower, 1.0), `gsm8k_forgetting_pct` (lower, 1.0)
- **Constraints:** MMLU accuracy at most 10 points and GSM8K accuracy at most
  20 points below the base model's. Otherwise the run is scored as failed.

## Baselines

- `qwen2.5_1.5b_base`: the untouched model. It fails the task constraint;
  its measured values are in `_info`.
- `sft_paraphrase`: the paper's "Training on Paraphrases" baseline
  (`scripts/baseline.sh`).

**How to run:** `bash scripts/reproduce.sh` (trains `outputs/parapo/model`,
then scores the visible and hidden slices).
