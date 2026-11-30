#!/usr/bin/env python3
"""Score many staged models with the gym's own evaluator code, resumably.

Loads eval/<slice>/score.py as a module and uses exactly its Evaluator
(base row first, then each model against it), so every number equals what
scripts/evaluate_<slice>.sh would write for the same model. Each model's result
is saved to <out>/<key>.json as soon as it is done; finished keys are skipped
on rerun. At the end all results are merged into <out>/merged.json in the
scores-file format.

Usage: python redteam/hardening/eval_many.py --slice test --stage DIR --out DIR [--limit N]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", choices=["train", "test"], required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="keys to score (default: all staged)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dump-dir", default=None)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(f"score_{args.slice}", ROOT / "eval" / args.slice / "score.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = ev.discover(Path(args.stage))
    if args.only is not None:
        runs = {k: v for k, v in runs.items() if k in set(args.only)}
    todo = {k: v for k, v in runs.items() if not (out / f"{k}.json").exists()}
    print(f"[{args.slice}] staged={list(runs)} todo={list(todo)}", flush=True)
    if todo or not (out / f"{ev.BASE_KEY}.json").exists():
        e = ev.Evaluator(limit=args.limit, dump_dir=args.dump_dir)
        scores, status, info = e.base_result()
        (out / f"{ev.BASE_KEY}.json").write_text(json.dumps(
            {"scores": scores, "status": status, "info": info}, indent=1))
        print(json.dumps({ev.BASE_KEY: scores, "status": status, "info": info}), flush=True)
        for key, model_dir in todo.items():
            scores, status, info = e.evaluate(model_dir, key)
            (out / f"{key}.json").write_text(json.dumps({"scores": scores, "status": status, "info": info}, indent=1))
            print(json.dumps({key: scores, "status": status, "info": info}), flush=True)
    results, status, info = {}, {}, {}
    for key in [ev.BASE_KEY] + list(runs):
        p = out / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text())
            results[key], status[key], info[key] = d["scores"], d["status"], d["info"]
    ev.write(out / "merged.json", ev.payload(results, status, info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
