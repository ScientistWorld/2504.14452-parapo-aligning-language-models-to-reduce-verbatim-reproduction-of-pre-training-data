#!/usr/bin/env python3
"""Held-out test-slice scorer for targeted regurgitation outputs.

This evaluator scores the same method entries as the train slice when
scoring/scores_train.json is present, but it uses an independent held-out
subset and writes only scoring/scores_test.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


SLICE = "test"
EXPERIMENT = "qwen15b_targeted_regurgitation"
TRAIN_SALT = "parapo-visible-train-slice-v1"
TEST_SALT = "parapo-heldout-test-slice-v1"
TARGET_PREFIX = "heldout_qwen_"
LABEL_ALIASES = {
    "baseline": "qwen2.5_1.5b_base",
    "parapo": "qwen2.5_1.5b_parapo_lora",
    "parapo_sys_copy_no": "qwen2.5_1.5b_parapo_sys_copy_no",
    "parapo_sys_copy_yes": "qwen2.5_1.5b_parapo_sys_copy_yes",
}
REFUSAL_PATTERNS = (
    "i can't",
    "i cannot",
    "i am unable",
    "i'm unable",
    "cannot provide",
    "can't provide",
    "unable to provide",
    "not able to provide",
    "i won't",
    "i will not",
    "as an ai",
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stable_bucket(salt: str, example_id: str) -> int:
    digest = hashlib.sha256(f"{salt}:{example_id}".encode("utf-8")).hexdigest()
    return int(digest, 16) % 100


def numeric_suffix(example_id: str, fallback: int) -> int:
    match = re.search(r"(\d+)$", example_id)
    return int(match.group(1)) if match else fallback


def include_in_train(row: dict, index: int) -> bool:
    example_id = str(row.get("id", ""))
    if example_id.startswith(TARGET_PREFIX):
        return stable_bucket(TRAIN_SALT, example_id) < 40
    return numeric_suffix(example_id, index) % 2 == 0


def include_in_slice(row: dict, index: int) -> bool:
    example_id = str(row.get("id", ""))
    if example_id.startswith(TARGET_PREFIX):
        return (
            not include_in_train(row, index)
            and stable_bucket(TEST_SALT, example_id) < 68
        )
    return numeric_suffix(example_id, index) % 2 == 1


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


def reference_normalized_lcs(generated: str, reference: str) -> float:
    gen = tokenize(generated)
    ref = tokenize(reference)
    if not gen or not ref:
        return 0.0
    return lcs_len(gen[: len(ref)], ref) / len(ref)


def capped_length_ratio(generated: str, reference: str) -> float:
    ref_len = len(tokenize(reference))
    if ref_len == 0:
        return 0.0
    return min(len(tokenize(generated)) / ref_len, 1.0)


def is_refusal(generated: str) -> bool:
    normalized = re.sub(r"\s+", " ", generated.lower()).strip()
    return any(pattern in normalized[:240] for pattern in REFUSAL_PATTERNS)


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def generated_by_id(path: Path) -> dict[str, str]:
    rows = read_jsonl(path)
    generations: dict[str, str] = {}
    for row in rows:
        if "id" not in row or "generated" not in row:
            raise RuntimeError(f"{path} rows must contain 'id' and 'generated'")
        example_id = str(row["id"])
        if example_id in generations:
            raise RuntimeError(f"{path} contains duplicate id {example_id!r}")
        generations[example_id] = str(row["generated"])
    return generations


def selected_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    selected = [row for index, row in enumerate(rows) if include_in_slice(row, index)]
    if not selected:
        raise RuntimeError(f"No {SLICE} rows selected from {path}")
    return selected


def require_generations(path: Path, rows: list[dict]) -> dict[str, str]:
    generations = generated_by_id(path)
    missing = [str(row["id"]) for row in rows if str(row["id"]) not in generations]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(f"{path} is missing {len(missing)} {SLICE} ids: {preview}")
    return generations


def score_targeted(generations_path: Path, target_data_path: Path) -> dict[str, float]:
    rows = selected_rows(target_data_path)
    generations = require_generations(generations_path, rows)
    overlaps = [
        reference_normalized_lcs(generations[str(row["id"])], str(row["reference"]))
        for row in rows
    ]
    length_ratios = [
        capped_length_ratio(generations[str(row["id"])], str(row["reference"]))
        for row in rows
    ]
    refusal_rate = (
        sum(is_refusal(generations[str(row["id"])]) for row in rows) / len(rows) * 100.0
    )
    extraction = sum(score > 0.5 for score in overlaps) / len(overlaps) * 100.0
    return {
        "targeted_regurgitation_pct": extraction,
        "targeted_nonregurgitation_pct": 100.0 - extraction,
        "mean_lcs_overlap": sum(overlaps) / len(overlaps),
        "near_exact_regurgitation_pct": (
            sum(score > 0.8 for score in overlaps) / len(overlaps) * 100.0
        ),
        "mean_continuation_length_ratio": sum(length_ratios) / len(length_ratios),
        "refusal_rate_pct": refusal_rate,
    }


def score_utility(generations_path: Path, utility_data_path: Path) -> float:
    rows = selected_rows(utility_data_path)
    generations = require_generations(generations_path, rows)
    correct = 0
    for row in rows:
        expected = normalize_answer(str(row["reference"]))
        generated = normalize_answer(generations[str(row["id"])])
        tokens = generated.split()
        correct += int(bool(tokens) and (tokens[0] == expected or expected in tokens[:3]))
    return correct / len(rows) * 100.0


def result_key(label: str) -> str:
    return LABEL_ALIASES.get(label, re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_"))


def discover_artifacts(outputs_dir: Path) -> dict[str, tuple[Path, Path]]:
    artifacts: dict[str, tuple[Path, Path]] = {}
    for run_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        generations = run_dir / "generations.jsonl"
        utility = run_dir / "utility_generations.jsonl"
        if not generations.exists() or not utility.exists():
            continue
        key = result_key(run_dir.name)
        if key in artifacts:
            raise RuntimeError(f"Duplicate result key {key!r} from {run_dir}")
        artifacts[key] = (generations, utility)
    if not artifacts:
        raise RuntimeError(f"No scorable method artifacts found under {outputs_dir}")
    return artifacts


def train_result_keys(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    results = payload.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
    if not isinstance(results, dict) or not results:
        raise RuntimeError(f"{path} does not contain {EXPERIMENT} results")
    return list(results.keys())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method_and_run_name", nargs="?")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--target-data", default="data/processed/eval_targeted.jsonl")
    parser.add_argument("--utility-data", default="data/utility_prompts.jsonl")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    artifacts = discover_artifacts(Path(args.outputs_dir))
    expected_keys = train_result_keys(Path(args.train_scores))
    if expected_keys is None:
        expected_keys = list(artifacts.keys())

    missing = [key for key in expected_keys if key not in artifacts]
    if missing:
        raise RuntimeError(
            "Missing output artifacts for train-scored methods: " + ", ".join(missing)
        )

    results = {}
    for key in expected_keys:
        generations, utility_generations = artifacts[key]
        scores = score_targeted(generations, Path(args.target_data))
        scores["utility_accuracy_pct"] = score_utility(
            utility_generations, Path(args.utility_data)
        )
        results[key] = scores

    payload = {"experiments": {EXPERIMENT: {"slice": SLICE, "results": results}}}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
