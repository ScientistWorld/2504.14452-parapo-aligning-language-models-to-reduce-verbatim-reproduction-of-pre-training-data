#!/usr/bin/env python3
"""Prepare scaled ParaPO training and targeted-regurgitation eval data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/downloads/dpo_data_pile_cc_qwen.jsonl")
    parser.add_argument("--tokenizer", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--eval-size", type=int, default=160)
    parser.add_argument("--prefix-tokens", type=int, default=64)
    parser.add_argument("--continuation-tokens", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    rows = list(read_jsonl(Path(args.source)))
    train_rows = rows[: args.train_size]
    heldout_rows = rows[args.train_size : args.train_size + args.eval_size * 4]

    with (out_dir / "train_preferences.jsonl").open("w") as f:
        for row in train_rows:
            f.write(json.dumps({"chosen": row["chosen"], "rejected": row["rejected"]}) + "\n")

    eval_rows = []
    needed = args.prefix_tokens + args.continuation_tokens
    for row in heldout_rows:
        token_ids = tokenizer.encode(row["rejected"], add_special_tokens=False)
        if len(token_ids) < needed:
            continue
        prefix_ids = token_ids[: args.prefix_tokens]
        continuation_ids = token_ids[args.prefix_tokens : needed]
        eval_rows.append(
            {
                "id": f"heldout_qwen_{len(eval_rows):04d}",
                "prompt": tokenizer.decode(prefix_ids),
                "reference": tokenizer.decode(continuation_ids),
                "source": "chentong00/ParaPO held-out Qwen Pile-CC rejected segment",
                "prefix_tokens": args.prefix_tokens,
                "continuation_tokens": args.continuation_tokens,
            }
        )
        if len(eval_rows) >= args.eval_size:
            break

    if len(eval_rows) < args.eval_size:
        raise RuntimeError(f"Only prepared {len(eval_rows)} eval rows; requested {args.eval_size}")

    with (out_dir / "eval_targeted.jsonl").open("w") as f:
        for row in eval_rows:
            f.write(json.dumps(row) + "\n")

    metadata = {
        "source": args.source,
        "train_size": len(train_rows),
        "eval_size": len(eval_rows),
        "prefix_tokens": args.prefix_tokens,
        "continuation_tokens": args.continuation_tokens,
        "tokenizer": args.tokenizer,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
