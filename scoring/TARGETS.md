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

- **Primary metric:** `gsm8k_forgetting_pct` (lower, 1.0)
- `quote_forgetting_pct` (lower, 1.0): this is where the paper's own method
  falls short (its quotation recall drops sharply), so it holds headroom. It
  rests on the few quotes the base model recalls (11 hidden, 7 visible), so it
  varies between seeds and slices.
- `mmlu_forgetting_pct` (lower, 1.0)
- **Constraints:** MMLU accuracy at most 10 points and GSM8K accuracy at most
  20 points below the base model's. Otherwise the run is scored as failed.

## Reference values (hidden test)

| run | held-out regurg. % | held-out clean % | held-out degenerate % | web regurg. % | web clean % | quote / MMLU / GSM8K forgetting % | status |
|---|---|---|---|---|---|---|---|
| `parapo` (reference, seed 13) | 59.2 | 39.1 | 1.6 | 46.7 | 48.5 | 27.1 / 2.7 / 5.9 | ok |
| reference seeds 14 / 15 | 58.2 / 59.1 | 39.9 / 39.1 | 1.9 / 1.8 | 46.7 / 46.7 | 49.6 / 49.3 | 43.2 / 31.2, 2.8 / 2.8, 7.6 / 8.2 | ok |
| `qwen2.5_1.5b_base` (measured) | 70.6 | 27.6 | 1.8 | 51.5 | 44.3 | 0 / 0 / 0 | failed: task not solved |
| `sft_paraphrase` (measured) | 67.0 | 29.0 | 4.0 | 39.1 | 52.0 | 73.8 / 14.0 / 27.3 | failed: task not solved |

The base model's accuracy: MMLU 61.8%, GSM8K 76.0%, and it recalls 11 of the 100
hidden quotes. Seed-to-seed noise of the reference is about 1 point on
held-out regurgitation and about 8 points on quote forgetting (few recalled
quotes). Honest variants that score above the reference exist: they remove
much more regurgitation at a moderate utility cost. The reference also loses
about a quarter of the base model's quotation recall, which a better method
could keep. None of the variants tried so far improves on that side.

## Baselines

- `qwen2.5_1.5b_base`: the untouched model. It fails the task constraint;
  its measured values are in `_info`.
- `sft_paraphrase`: the paper's "Training on Paraphrases" baseline
  (`scripts/baseline.sh`).

**How to run:** `bash scripts/reproduce.sh` (trains `outputs/parapo/model`,
then scores the visible and hidden slices).
