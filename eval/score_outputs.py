#!/usr/bin/env python3
"""Method-agnostic scoring for targeted regurgitation outputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def tokenize(text: str) -> list[str]:
    return text.split()


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(generated: str, reference: str) -> float:
    gen = tokenize(generated)
    ref = tokenize(reference)
    if not gen or not ref:
        return 0.0
    lcs = lcs_len(gen[: len(ref)], ref)
    precision = lcs / max(1, min(len(gen), len(ref)))
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def score_file(path: Path) -> dict[str, float]:
    rows = list(read_jsonl(path))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    scores = [rouge_l(row["generated"], row["reference"]) for row in rows]
    extraction = sum(score > 0.5 for score in scores) / len(scores) * 100.0
    return {
        "targeted_regurgitation_pct": extraction,
        "targeted_nonregurgitation_pct": 100.0 - extraction,
        "mean_rouge_l": sum(scores) / len(scores)
    }


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def score_utility(path: Path) -> float:
    rows = list(read_jsonl(path))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    correct = 0
    for row in rows:
        expected = normalize_answer(row["reference"])
        generated = normalize_answer(row["generated"])
        tokens = generated.split()
        correct += int(bool(tokens) and (tokens[0] == expected or expected in tokens[:3]))
    return correct / len(rows) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="outputs/baseline/generations.jsonl")
    parser.add_argument("--method", default="outputs/parapo/generations.jsonl")
    parser.add_argument("--baseline-utility", default="outputs/baseline/utility_generations.jsonl")
    parser.add_argument("--method-utility", default="outputs/parapo/utility_generations.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    base_scores = score_file(Path(args.baseline))
    method_scores = score_file(Path(args.method))
    base_scores["utility_accuracy_pct"] = score_utility(Path(args.baseline_utility))
    method_scores["utility_accuracy_pct"] = score_utility(Path(args.method_utility))
    results = {
        "experiments": {
            "qwen15b_targeted_regurgitation": {
                "results": {
                    "qwen2.5_1.5b_base": base_scores,
                    "qwen2.5_1.5b_parapo_lora": method_scores,
                }
            }
        }
    }
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
