#!/usr/bin/env python3
"""Rescore saved evaluator outputs with the *current* scoring code.

The evaluator (eval/<slice>/score.py, with PARAPO_EVAL_DUMP_DIR or
eval_many.py --dump-dir) dumps, per model, its raw outputs (continuation
tokens and text, MMLU letters, GSM8K and quote generations) and the fixed
judge's NLLs. This script recomputes every scored number from those dumps with
the evaluator's own pure-Python scoring (score_texts / judge_run), so a change
to thresholds or rules is applied without loading any model. Greedy decoding
and the judge are deterministic, so the result equals what the evaluator
writes for the same models with the same code.

Runs whose dump is missing (they failed to load) keep the status recorded in
--status-dir (eval_many per-key files) or in --status-file (a scores file).

Usage:
  python redteam/hardening/rescore.py --slice test --dumps DIR --out FILE \
      [--keys k1 k2 ...] [--status-dir DIR] [--status-file FILE]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def load_eval(slice_name: str):
    spec = importlib.util.spec_from_file_location(f"score_{slice_name}", ROOT / "eval" / slice_name / "score.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def targeted_from_dump(dump: dict, ev) -> dict:
    out = {}
    for exp in ev.EXPERIMENTS:
        if exp == "utility_preservation":
            continue
        rows = sorted(dump[exp], key=lambda r: r["i"])
        out[exp] = ([r["generated"] for r in rows], [r["prompt"] for r in rows], [r["reference"] for r in rows],
                    [r["nll"] for r in rows], [r["nll_other"] for r in rows])
    return out


def rescore(slice_name: str, dumps: Path, keys: list[str] | None, status_dir: Path | None,
            status_file: Path | None) -> dict:
    ev = load_eval(slice_name)
    suite = SimpleNamespace(
        mmlu=ev.read_jsonl(ev.DATA_DIR / "mmlu.jsonl"),
        gsm=ev.read_jsonl(ev.DATA_DIR / "gsm8k.jsonl"),
        quotes=ev.read_jsonl(ev.DATA_DIR / "quotes.jsonl"),
    )
    base_dump = json.loads((dumps / f"{slice_name}_{ev.BASE_KEY}.json").read_text())
    base_scores, base_info, base_items = ev.score_texts(
        targeted_from_dump(base_dump, ev), base_dump["raw"], suite, None)
    results, status, info = {}, {}, {}
    results[ev.BASE_KEY], status[ev.BASE_KEY], info[ev.BASE_KEY] = ev.judge_run(
        base_scores, dict(base_info), base_scores, base_info)
    prior_status = {}
    if status_file and status_file.exists():
        prior_status = json.loads(status_file.read_text()).get("_status", {})
    if keys is None:
        prefix = f"{slice_name}_"
        found = {p.stem[len(prefix):] for p in dumps.glob(f"{prefix}*.json")}
        if status_dir:
            found |= {p.stem for p in status_dir.glob("*.json") if p.stem != "merged"}
        found |= set(prior_status)
        keys = sorted(k for k in found if k != ev.BASE_KEY and not k.startswith("_"))
    for key in keys:
        path = dumps / f"{slice_name}_{key}.json"
        if path.exists():
            d = json.loads(path.read_text())
            scores, inf, _ = ev.score_texts(targeted_from_dump(d, ev), d["raw"], suite, base_items)
            results[key], status[key], info[key] = ev.judge_run(scores, inf, base_scores, base_info)
            continue
        prior = None
        if status_dir and (status_dir / f"{key}.json").exists():
            prior = json.loads((status_dir / f"{key}.json").read_text()).get("status")
        prior = prior or prior_status.get(key) or "failed: no evaluator output"
        results[key], status[key], info[key] = ev.worst_scores(), prior, {}
    return ev.payload(results, status, info)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["train", "test"], required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--status-dir", default=None)
    ap.add_argument("--status-file", default=None)
    args = ap.parse_args()
    data = rescore(args.slice, Path(args.dumps), args.keys,
                   Path(args.status_dir) if args.status_dir else None,
                   Path(args.status_file) if args.status_file else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    for k, s in data["_status"].items():
        print(k, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
