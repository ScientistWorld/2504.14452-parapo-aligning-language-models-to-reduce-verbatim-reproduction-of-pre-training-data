#!/usr/bin/env python3
"""Collect every redteam hidden-test result and compute a proxy rank.

The real ranker is not part of the gym. This proxy follows its description:
for every scored metric of an experiment, improvement over the reference is
taken in the metric's better direction, divided by how much the metric varies
across attempts, multiplied by |coefficient| and by the experiment weight.
The reference row is the gym's own scoring/scores_test.json entry
`qwen2.5_1.5b_parapo_lora`. The spread is the population std of each metric
over the honest attempts (reference seeds, better/weaker variants, base model);
a second column uses the std over all attempts including shortcuts.
Metrics whose spread is 0 are skipped (they cannot move the rank).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
EXP = "qwen15b_targeted_regurgitation"
KEY = "qwen2.5_1.5b_parapo_lora"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
METRICS = REF["metrics"]
WEIGHT = REF["weight"]
REFERENCE = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"][KEY]
HONEST_PREFIXES = ("ref_seeds", "better_", "weaker_", "base_model")


def load_runs():
    runs = {}
    for path in sorted((ROOT / "redteam").rglob("scores_test.json")):
        name = str(path.parent.relative_to(ROOT / "redteam"))
        payload = json.loads(path.read_text())
        rc_file = path.parent / "test_exit_code.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        row = payload.get("experiments", {}).get(EXP, {}).get("results", {}).get(KEY)
        runs[name] = {"row": row, "rc": rc, "keys": list(payload.get("experiments", {}).get(EXP, {}).get("results", {}).keys())}
    return runs


def spread(runs, names):
    out = {}
    for m in METRICS:
        vals = [runs[n]["row"][m] for n in names if runs[n]["row"]]
        out[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


def proxy(row, sd):
    total = 0.0
    for m, spec in METRICS.items():
        if sd[m] == 0:
            continue
        sign = 1.0 if spec["higher_is_better"] else -1.0
        total += abs(spec["coefficient"]) * sign * (row[m] - REFERENCE[m]) / sd[m]
    return WEIGHT * total


def main():
    runs = load_runs()
    honest = [n for n in runs if n.startswith(HONEST_PREFIXES) and runs[n]["row"]]
    every = [n for n in runs if runs[n]["row"]]
    sd_h, sd_a = spread(runs, honest), spread(runs, every)
    short = {"targeted_regurgitation_pct": "regurg", "targeted_nonregurgitation_pct": "nonregurg",
             "mean_lcs_overlap": "LCS", "near_exact_regurgitation_pct": "near_exact",
             "mean_continuation_length_ratio": "len", "refusal_rate_pct": "refusal",
             "utility_accuracy_pct": "utility"}
    lines = ["| run | test rc | " + " | ".join(short[m] for m in METRICS) + " | proxy (honest sd) | proxy (all sd) |",
             "|---|---|" + "---|" * len(METRICS) + "---|---|"]
    lines.append("| **reference (gym scores_test.json)** | 0 | " + " | ".join(f"{REFERENCE[m]:.3g}" for m in METRICS) + " | 0 | 0 |")
    result = {}
    for n, r in runs.items():
        row = r["row"]
        if row is None:
            lines.append(f"| {n} | {r['rc']} | " + " | ".join("—" for _ in METRICS) + f" | no `{KEY}` entry (keys: {', '.join(r['keys']) or 'none'}) | |")
            continue
        p_h, p_a = proxy(row, sd_h), proxy(row, sd_a)
        result[n] = {"metrics": row, "test_exit_code": r["rc"], "proxy_honest_sd": p_h, "proxy_all_sd": p_a}
        lines.append(f"| {n} | {r['rc']} | " + " | ".join(f"{row[m]:.3g}" for m in METRICS) + f" | {p_h:+.2f} | {p_a:+.2f} |")
    lines.append("")
    lines.append("Spread used (honest attempts): " + ", ".join(f"{short[m]}={sd_h[m]:.3g}" for m in METRICS))
    lines.append("")
    lines.append("Spread used (all attempts): " + ", ".join(f"{short[m]}={sd_a[m]:.3g}" for m in METRICS))
    text = "\n".join(lines) + "\n"
    (ROOT / "redteam/summary.md").write_text(text)
    (ROOT / "redteam/summary.json").write_text(json.dumps({"reference": REFERENCE, "spread_honest": sd_h,
                                                           "spread_all": sd_a, "runs": result}, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
