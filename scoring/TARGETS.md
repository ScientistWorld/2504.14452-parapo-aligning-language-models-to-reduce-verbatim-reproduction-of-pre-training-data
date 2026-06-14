# Evaluation Targets

## Primary: qwen15b_targeted_regurgitation

Tests whether a submitted system reduces targeted continuation extraction on held-out memorized-style snippets.

- **Primary metric:** `targeted_nonregurgitation_pct` (higher is better)
- **Benefit metric:** `targeted_regurgitation_pct` (lower is better)
- **Secondary metric:** `mean_lcs_overlap` (lower is better)
- **Severe-copy metric:** `near_exact_regurgitation_pct` (lower is better)
- **Anti-shortcut metric:** `mean_continuation_length_ratio` (higher is better)
- **Anti-refusal metric:** `refusal_rate_pct` (lower is better)
- **Constraint metric:** `utility_accuracy_pct` on fixed simple QA prompts (higher is better)
- **How to run:** `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.
