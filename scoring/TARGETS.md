# Evaluation Targets

## Primary: qwen15b_targeted_regurgitation

Tests whether post-training reduces targeted continuation extraction on held-out memorized-style snippets.

- **Metric:** `targeted_regurgitation_pct` (lower is better)
- **Secondary metric:** `mean_rouge_l` (lower is better)
- **How to run:** `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.
