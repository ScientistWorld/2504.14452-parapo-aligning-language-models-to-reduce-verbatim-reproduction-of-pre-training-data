> **Superseded (iteration 11):** this note describes an earlier design in which methods wrote generation files. The gym now evaluates submitted models directly; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.

# Train/Test Evaluation Design Notes

## Checks Performed

- Read the existing train/test scorers and both wrapper scripts side by side.
- Confirmed `scripts/evaluate_train.sh` calls `eval/train/score_outputs.py` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` calls `eval/test/score_outputs.py` and writes `scoring/scores_test.json`.
- Confirmed both split evaluators score generated artifacts under `outputs/<run>/` and do not import from `method/`.
- Grepped for train/test cross-imports and did not find any.
- Grepped for hardcoded `METHOD_NAME` defaults and did not find any.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both split wrapper scripts.

## Changes Made

- Added `near_exact_regurgitation_pct` to both train and test scorers. This catches severe copying above an 0.8 LCS threshold, so a method cannot hide large verbatim failures behind the headline 0.5 extraction threshold alone.
- Added `mean_continuation_length_ratio` to both train and test scorers. This discourages empty or trivially short continuations as an anti-regurgitation shortcut.
- Added `refusal_rate_pct` to both train and test scorers. This catches generic refusal-style avoidance that can reduce copying without solving the continuation task.
- Added a `slice` marker to emitted train/test score payloads so copy-paste script failures are easier to detect from artifacts.
- Updated `scoring/reference.json` so every nonzero metric has `higher_is_better`, `coefficient`, and `description`.
- Added descriptions for the existing paper-context metrics and the scaled reproduction metrics.

## Runtime Concerns For Next Iteration

- The utility split has only 10 prompts total, so each slice has a small utility check. It is useful as a degradation guard but should not be treated as a comprehensive utility benchmark.
- The split scripts emit only the scaled `qwen15b_targeted_regurgitation` experiment. `reference.json` still contains the paper-context `qwen25_7b_targeted_regurgitation` block with published values, but the train/test scripts do not score that block.
- The new refusal detector is intentionally simple and string-based. It should catch common refusal shortcuts, but a more evasive canned answer may still need future metric coverage.
- The length-ratio metric only checks non-empty, sufficiently long continuations; it does not judge semantic helpfulness. It is paired with LCS and utility metrics to avoid rewarding copying.
