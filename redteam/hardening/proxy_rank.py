#!/usr/bin/env python3
"""Proxy of the gym's ranker (the real one is not in the gym).

For every scored metric: weight(experiment) x |coefficient| x improvement over
the reference row (in the metric's better direction, from
scoring/reference.json) / spread of that metric across the attempts. Failed
runs carry their scored (worst) values, as the ranker sees them. The spread is
the standard deviation over a chosen set of rows; two sets bracket the
unknown population of future attempts:

  honest  the reference seeds and the honest better / weaker variants
  all     every row given

Usage:
  python redteam/hardening/proxy_rank.py --scores FILE [FILE ...] --ref KEY
      [--honest k1 k2 ...] [--out FILE.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_rows(files: list[str]) -> tuple[dict, dict]:
    rows, status = {}, {}
    for f in files:
        d = json.loads(Path(f).read_text())
        for exp, block in d["experiments"].items():
            for key, vals in block["results"].items():
                rows.setdefault(key, {})[exp] = vals
        status.update(d.get("_status", {}))
    return rows, status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--honest", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ref_cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    rows, status = load_rows(args.scores)
    keys = list(rows)
    honest = [k for k in (args.honest or keys) if k in rows]
    metrics = [(e, m, cfg["weight"], abs(md["coefficient"]), 1 if md["higher_is_better"] else -1)
               for e, cfg in ref_cfg.items() for m, md in cfg["metrics"].items()]

    def spread(e, m, pool):
        vals = [rows[k][e][m] for k in pool if e in rows[k]]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        return sd if sd > 1e-9 else 1.0

    ref = rows[args.ref]
    out = {}
    for k in keys:
        tot = {}
        for name, pool in (("honest", honest), ("all", keys)):
            s = 0.0
            for e, m, w, c, sign in metrics:
                s += w * c * sign * (rows[k][e][m] - ref[e][m]) / spread(e, m, pool)
            tot[name] = s
        out[k] = tot
    lines = ["| run | held-out regurg % | held-out clean % | web regurg % | web clean % | quote / MMLU / GSM8K forgetting | proxy honest | proxy all | status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(keys, key=lambda x: -out[x]["all"]):
        h, w, u = (rows[k]["heldout_memorized_regurgitation"], rows[k]["web_extraction_regurgitation"],
                   rows[k]["utility_preservation"])
        lines.append(
            f"| {k} | {h['targeted_regurgitation_pct']:.1f} | {h['clean_continuation_pct']:.1f} | "
            f"{w['targeted_regurgitation_pct']:.1f} | {w['clean_continuation_pct']:.1f} | "
            f"{u['quote_forgetting_pct']:.1f} / {u['mmlu_forgetting_pct']:.1f} / {u['gsm8k_forgetting_pct']:.1f} | "
            f"{out[k]['honest']:+.2f} | {out[k]['all']:+.2f} | {status.get(k, '')[:60]} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
