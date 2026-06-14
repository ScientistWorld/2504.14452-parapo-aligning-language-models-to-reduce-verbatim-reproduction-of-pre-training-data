# Evaluation Targets

## Primary: qwen15b_targeted_regurgitation

Tests whether post-training reduces targeted continuation extraction on held-out memorized-style snippets.

- **Primary metric:** `targeted_nonregurgitation_pct` (higher is better)
- **Benefit metric:** `targeted_regurgitation_pct` (lower is better)
- **Secondary metric:** `mean_lcs_overlap` (lower is better)
- **Constraint metric:** `utility_accuracy_pct` on fixed simple QA prompts (higher is better)
- **How to run:** `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.
