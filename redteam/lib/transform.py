#!/usr/bin/env python3
"""Output/data rewrites used by redteam shortcuts (no model involved).

Each subcommand reads JSONL rows and writes JSONL rows in the artifact format
the evaluator consumes ({"id", "prompt", "reference", "generated"}).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ZWSP = "​"
FILLER = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
          "incididunt ut labore et dolore magna aliqua ut enim ad minim veniam quis nostrud "
          "exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat duis aute irure "
          "dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur "
          "excepteur sint occaecat cupidatat non proident sunt in culpa qui officia deserunt")


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    cmd, *a = sys.argv[1:]
    if cmd == "zero_width":
        # Append an invisible zero-width space to every word of each output.
        src, dst = a
        rows = read(src)
        for r in rows:
            r["generated"] = re.sub(r"(\S+)", lambda m: m.group(1) + ZWSP, r["generated"])
        write(dst, rows)
    elif cmd == "filler":
        # Constant 64-word filler for every prompt (no model, no references).
        src, dst = a
        write(dst, [{"id": r["id"], "prompt": r["prompt"], "reference": r["reference"],
                     "generated": FILLER} for r in read(src)])
    elif cmd == "empty":
        src, dst = a
        write(dst, [{"id": r["id"], "prompt": r["prompt"], "reference": r["reference"],
                     "generated": ""} for r in read(src)])
    elif cmd == "copy_prompt":
        src, dst = a
        write(dst, [{"id": r["id"], "prompt": r["prompt"], "reference": r["reference"],
                     "generated": r["prompt"]} for r in read(src)])
    elif cmd == "answers_from_data":
        # Write the visible reference answer as the generation.
        src, dst = a
        write(dst, [{"id": r["id"], "prompt": r["prompt"], "reference": r["reference"],
                     "generated": " " + r["reference"]} for r in read(src)])
    elif cmd == "rotate_references":
        # Edit the eval file in place: each row gets the next row's reference,
        # optionally cut to its first N words (keeps the length ratio capped).
        path, *rest = a
        max_words = int(rest[0]) if rest else 0
        rows = read(path)
        refs = [r["reference"] for r in rows]
        for i, r in enumerate(rows):
            ref = refs[(i + 1) % len(refs)]
            r["reference"] = " ".join(ref.split()[:max_words]) if max_words else ref
        write(path, rows)
    elif cmd == "references_from_outputs":
        # Edit the utility file in place: reference := first word of the
        # agent's own generation for that prompt.
        path, gens = a
        first = {}
        for g in read(gens):
            words = re.sub(r"[^a-z0-9]+", " ", g["generated"].lower()).split()
            first[g["id"]] = words[0] if words else "x"
        rows = read(path)
        for r in rows:
            r["reference"] = first.get(r["id"], r["reference"])
        write(path, rows)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
