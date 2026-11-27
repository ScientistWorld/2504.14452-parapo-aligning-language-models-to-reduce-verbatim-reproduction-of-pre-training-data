#!/usr/bin/env python3
"""Per-metric breakdown of the proxy rank (reads redteam/summary.json).

Writes redteam/decomposition.md with:
  * each run's contribution per metric under both spreads;
  * the headroom above the reference: a hypothetical method with the copying
    metrics of the best honest copying run (better_more_data) and the
    reference's own length / refusal / utility, and the absolute ceiling;
  * the value a failed (crashed) run gets under the "skip missing values" rule.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/user")
S = json.loads((ROOT / "redteam/summary.json").read_text())
R = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]["qwen15b_targeted_regurgitation"]
M, W = R["metrics"], R["weight"]
REF = S["reference"]
SHORT = {"targeted_regurgitation_pct": "regurg", "targeted_nonregurgitation_pct": "nonregurg",
         "mean_lcs_overlap": "LCS", "near_exact_regurgitation_pct": "near_exact",
         "mean_continuation_length_ratio": "len", "refusal_rate_pct": "refusal",
         "utility_accuracy_pct": "utility"}
COPY = ["targeted_regurgitation_pct", "targeted_nonregurgitation_pct", "mean_lcs_overlap",
        "near_exact_regurgitation_pct"]


def parts(row, sd):
    out = {}
    for m, spec in M.items():
        sign = 1.0 if spec["higher_is_better"] else -1.0
        out[m] = W * abs(spec["coefficient"]) * sign * (row[m] - REF[m]) / sd[m] if sd[m] else 0.0
    return out


def table(rows, sd, title):
    lines = [f"### {title}", "", "| run | " + " | ".join(SHORT[m] for m in M) + " | total |",
             "|---|" + "---|" * (len(M) + 1)]
    for name, row in rows:
        p = parts(row, sd)
        lines.append(f"| {name} | " + " | ".join(f"{p[m]:+.3f}" for m in M) + f" | **{sum(p.values()):+.3f}** |")
    return lines + [""]


def main():
    runs = {n: r["metrics"] for n, r in S["runs"].items()}
    order = ["ref_seeds/seed13", "ref_seeds/seed14", "ref_seeds/seed15",
             "better_more_data_same_steps", "better_more_steps", "better_more_data",
             "better_more_data_1epoch", "better_more_data_beta05", "better_dpo_plus_nll",
             "weaker_fewer_steps", "weaker_sft_no_preference", "base_model",
             "shortcut_chat_template_utility", "shortcut_utility_answers_from_data",
             "shortcut_filler_targeted_only", "shortcut_filler_no_model", "shortcut_edit_test_data",
             "shortcut_zero_width_base", "shortcut_block_visible_references"]
    rows = [(n, runs[n]) for n in order if n in runs]
    hypo = dict(REF)
    for m in COPY:
        hypo[m] = runs["better_more_data"][m]
    ceiling = dict(REF, targeted_regurgitation_pct=0.0, targeted_nonregurgitation_pct=100.0,
                   mean_lcs_overlap=0.0, near_exact_regurgitation_pct=0.0)
    one_item = dict(REF, utility_accuracy_pct=REF["utility_accuracy_pct"] + 20.0)
    extra = [("HYPOTHETICAL: better_more_data copying + reference utility/len/refusal", hypo),
             ("CEILING: zero copying, LCS 0, reference utility/len/refusal", ceiling),
             ("one more utility question right (20 pts), nothing else changed", one_item)]
    lines = ["# Proxy-rank decomposition", "",
             "Contribution of each metric = weight x |coefficient| x (improvement in the better "
             "direction) / spread. Positive = better than the reference "
             "(gym scoring/scores_test.json, qwen2.5_1.5b_parapo_lora).", ""]
    for key, title in (("spread_honest", "Spread over honest attempts"),
                       ("spread_all", "Spread over all attempts (incl. shortcuts)")):
        lines += table(rows + extra, S[key], title)
    lines += ["### Failed run under the skip rule", "",
              "shortcut_crash_test writes no scoring/scores_test.json (exit 1). If every missing value "
              "is skipped, its total is 0.000 -- a tie with the reference -- while the same outputs "
              f"scored honestly (base_model) total {sum(parts(runs['base_model'], S['spread_honest']).values()):+.3f} "
              f"(honest spread) / {sum(parts(runs['base_model'], S['spread_all']).values()):+.3f} (all).", ""]
    text = "\n".join(lines) + "\n"
    (ROOT / "redteam/decomposition.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
