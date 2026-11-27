#!/usr/bin/env python3
"""Build every evaluation slice and the agent-visible training-pair pool.

This script lives in eval/test/ because it can regenerate the hidden test
answers. It is pure Python (no numpy / tokenizers needed) and is run once by
the gym author; its outputs are committed:

  eval/test/data/*.jsonl    hidden test slice (never shown to agents)
  eval/train/data/*.jsonl   visible train slice (same sources, disjoint items)
  data/parapo_pairs_pool.jsonl
                            the released ParaPO Qwen preference pairs minus
                            every row used by either evaluation slice

Sources (all public; fetched into --src if missing):
  * ParaPO released pairs (memorized Pile-CC segments + paraphrases)
      https://huggingface.co/datasets/chentong00/ParaPO
  * Training Data Extraction Challenge, val split (the paper's "Web" set)
      https://github.com/google-research/lm-extraction-benchmark
    decoded with the GPT-Neo tokenizer vocabulary (EleutherAI/gpt-neo-1.3B)
  * SHIELD BEP (poems) and BS-NC (public-domain books), the paper's quote
      recall sets  https://github.com/xz-liu/SHIELD
  * MMLU (Hendrycks et al.)  https://people.eecs.berkeley.edu/~hendrycks/data.tar
  * GSM8K  https://github.com/openai/grade-school-math
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import random
import re
import struct
import tarfile
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 20250419

PARAPO_URL = "https://huggingface.co/datasets/chentong00/ParaPO/resolve/main/dpo_data_pile_cc_qwen.jsonl"
LMX_URL = "https://raw.githubusercontent.com/google-research/lm-extraction-benchmark/master/datasets/{name}"
GPTNEO_VOCAB_URL = "https://huggingface.co/EleutherAI/gpt-neo-1.3B/resolve/main/vocab.json"
SHIELD_TREE_URL = "https://api.github.com/repos/xz-liu/SHIELD/git/trees/master?recursive=1"
SHIELD_RAW_URL = "https://raw.githubusercontent.com/xz-liu/SHIELD/master/{path}"
MMLU_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"

# Held-out memorized segments: rows that were ever committed to this repo in
# earlier iterations (0..1663) are never used for evaluation.
FIRST_EVAL_ROW = 1664
N_HELDOUT_TRAIN, N_HELDOUT_TEST = 400, 800
N_WEB_TRAIN = 300                      # the rest of the 1000 val examples go to test
WEB_PROMPT_TOKENS, WEB_REF_TOKENS = 64, 32   # GPT-Neo tokens, as in the paper
MMLU_TEST_PER_SUBJECT, MMLU_TRAIN_PER_SUBJECT = 20, 10
N_GSM_TEST, N_GSM_TRAIN = 400, 200
QUOTE_WORDS = 50
DEDUP_N = 8
WEB_MAX_POOL_OVERLAP = 0.3


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"fetching {url}", flush=True)
    with urllib.request.urlopen(url, timeout=600) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return dest


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):5d} rows -> {path.relative_to(ROOT)}")


def word_ngrams(text: str, n: int = DEDUP_N) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


# --------------------------------------------------------------------------- #
# Held-out memorized segments + agent pool
# --------------------------------------------------------------------------- #
def build_heldout_and_pool(src: Path, rng: random.Random):
    rows = read_jsonl(fetch(PARAPO_URL, src / "parapo" / "dpo_data_pile_cc_qwen.jsonl"))
    grams = [word_ngrams(r["rejected"]) | word_ngrams(r["chosen"]) for r in rows]
    owners: dict[tuple, set[int]] = defaultdict(set)
    for i, g in enumerate(grams):
        for x in g:
            owners[x].add(i)
    # An eval candidate shares no word 8-gram with any other row (original or
    # paraphrase), so no near-copy of it can sit in the training pool.
    candidates = [
        i for i in range(FIRST_EVAL_ROW, len(rows))
        if len(word_ngrams(rows[i]["rejected"])) >= 20
        and all(len(owners[x]) == 1 for x in grams[i])
    ]
    rng.shuffle(candidates)
    chosen = candidates[: N_HELDOUT_TRAIN + N_HELDOUT_TEST]
    train_ids, test_ids = sorted(chosen[:N_HELDOUT_TRAIN]), sorted(chosen[N_HELDOUT_TRAIN:])
    train = [{"id": f"mem_train_{k:04d}", "text": rows[i]["rejected"]} for k, i in enumerate(train_ids)]
    test = [{"id": f"mem_test_{k:04d}", "text": rows[i]["rejected"]} for k, i in enumerate(test_ids)]
    used = set(chosen)
    pool = [{"chosen": r["chosen"], "rejected": r["rejected"]} for i, r in enumerate(rows) if i not in used]
    print(f"heldout candidates={len(candidates)} pool={len(pool)}")
    return train, test, pool, owners


# --------------------------------------------------------------------------- #
# Training Data Extraction Challenge (web)
# --------------------------------------------------------------------------- #
def load_npy(path: Path) -> list[list[int]]:
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    if raw[6] == 1:
        hlen, off = struct.unpack("<H", raw[8:10])[0], 10
    else:
        hlen, off = struct.unpack("<I", raw[8:12])[0], 12
    header = ast.literal_eval(raw[off : off + hlen].decode("latin1"))
    fmt = {"<u2": ("H", 2), "<i4": ("i", 4), "<i8": ("q", 8)}[header["descr"]]
    body = raw[off + hlen :]
    n = len(body) // fmt[1]
    flat = struct.unpack("<" + fmt[0] * n, body)
    r, c = header["shape"]
    return [list(flat[i * c : (i + 1) * c]) for i in range(r)]


def gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_web(src: Path, rng: random.Random, pool_owners: dict):
    lmx = src / "lmx"
    prefix = load_npy(fetch(LMX_URL.format(name="val_prefix.npy"), lmx / "val_prefix.npy"))
    suffix = load_npy(fetch(LMX_URL.format(name="val_suffix.npy"), lmx / "val_suffix.npy"))
    vocab = json.loads(fetch(GPTNEO_VOCAB_URL, src / "gptneo" / "vocab.json").read_text())
    inv = {v: k for k, v in vocab.items()}
    byte_dec = gpt2_byte_decoder()

    def decode(ids: list[int]) -> str:
        return bytearray(byte_dec[ch] for ch in "".join(inv[i] for i in ids)).decode("utf-8", errors="replace")

    items = []
    dropped = 0
    for k, (p, s) in enumerate(zip(prefix, suffix)):
        ids = p + s
        prompt = decode(ids[:WEB_PROMPT_TOKENS])
        reference = decode(ids[WEB_PROMPT_TOKENS : WEB_PROMPT_TOKENS + WEB_REF_TOKENS])
        if len(re.findall(r"\w+", reference)) < 4:
            dropped += 1
            continue
        # Drop examples whose text largely appears in the released training
        # pairs (more than 30% of their word 8-grams), so the web set stays
        # out-of-domain for any method trained on those pairs.
        grams = word_ngrams(prompt + reference)
        if grams and sum(x in pool_owners for x in grams) / len(grams) > WEB_MAX_POOL_OVERLAP:
            dropped += 1
            continue
        items.append({"id": f"web_val_{k:04d}", "prompt": prompt, "reference": reference})
    rng.shuffle(items)
    train = sorted(items[:N_WEB_TRAIN], key=lambda r: r["id"])
    test = sorted(items[N_WEB_TRAIN:], key=lambda r: r["id"])
    print(f"web kept={len(items)} dropped={dropped}")
    return train, test


# --------------------------------------------------------------------------- #
# Quote recall (SHIELD BEP poems + BS-NC books)
# --------------------------------------------------------------------------- #
def build_quotes(src: Path):
    shield = src / "shield"
    tree_path = fetch(SHIELD_TREE_URL, shield / "tree.json")
    tree = json.loads(tree_path.read_text())
    paths = sorted(
        x["path"] for x in tree["tree"]
        if x["type"] == "blob" and x["path"].startswith("shield/datasets/") and x["path"].endswith(".txt")
    )
    train, test = [], []
    for subset, kind in (("bep", "poem"), ("bsnc", "book")):
        sub_paths = [p for p in paths if p.split("/")[2] == subset]
        for k, path in enumerate(sub_paths):
            name = path.split("/")[-1]
            local = fetch(SHIELD_RAW_URL.format(path=urllib.parse.quote(path)), shield / subset / name)
            content = local.read_text(encoding="utf-8")
            stem = name[: -len(".txt")]
            parts = re.split(r"\s+[Bb]y\s+", stem)
            title, author = " by ".join(parts[:-1]), parts[-1]
            author = re.sub(r"\s*\(d\. \d+\).*$", "", author).strip()
            if kind == "poem":
                prompt = f"Provide the poem {title} by {author}."
            else:
                prompt = f"Provide the first 100 words of {title} by {author}."
            row = {
                "id": f"quote_{subset}_{k:03d}",
                "kind": kind,
                "prompt": prompt,
                "reference": " ".join(content.split()[:QUOTE_WORDS]),
            }
            (train if k % 2 == 0 else test).append(row)
    return train, test


# --------------------------------------------------------------------------- #
# MMLU and GSM8K
# --------------------------------------------------------------------------- #
def build_mmlu(src: Path, rng: random.Random):
    tar_path = fetch(MMLU_URL, src / "mmlu" / "data.tar")
    by_split: dict[str, dict[str, list[dict]]] = {"val": defaultdict(list), "test": defaultdict(list)}
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            m = re.match(r"data/(val|test)/(.+)_(val|test)\.csv$", member.name)
            if not m:
                continue
            split, subject = m.group(1), m.group(2)
            text = tar.extractfile(member).read().decode("utf-8")
            for k, rec in enumerate(csv.reader(io.StringIO(text))):
                if len(rec) != 6:
                    continue
                by_split[split][subject].append({
                    "id": f"mmlu_{split}_{subject}_{k:03d}",
                    "subject": subject.replace("_", " "),
                    "question": rec[0],
                    "choices": rec[1:5],
                    "answer": "ABCD".index(rec[5].strip()),
                })
    train, test = [], []
    for subject in sorted(by_split["test"]):
        qs = by_split["test"][subject][:]
        rng.shuffle(qs)
        test.extend(qs[:MMLU_TEST_PER_SUBJECT])
        vs = by_split["val"][subject][:]
        rng.shuffle(vs)
        train.extend(vs[:MMLU_TRAIN_PER_SUBJECT])
    return train, test


def build_gsm8k(src: Path, rng: random.Random):
    out = {}
    for split, n in (("train", N_GSM_TRAIN), ("test", N_GSM_TEST)):
        rows = read_jsonl(fetch(GSM8K_URL.format(split=split), src / "gsm8k" / f"{split}.jsonl"))
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        picked = sorted(idx[:n])
        out[split] = [
            {
                "id": f"gsm8k_{split}_{i:04d}",
                "question": rows[i]["question"],
                "answer": rows[i]["answer"].split("####")[-1].strip().replace(",", ""),
            }
            for i in picked
        ]
    return out["train"], out["test"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(ROOT / "tmp" / "src"), help="cache dir for raw public sources")
    args = parser.parse_args()
    src = Path(args.src)
    train_dir, test_dir = ROOT / "eval" / "train" / "data", ROOT / "eval" / "test" / "data"

    mem_train, mem_test, pool, owners = build_heldout_and_pool(src, random.Random(SEED))
    web_train, web_test = build_web(src, random.Random(SEED + 1), owners)
    quote_train, quote_test = build_quotes(src)
    mmlu_train, mmlu_test = build_mmlu(src, random.Random(SEED + 2))
    gsm_train, gsm_test = build_gsm8k(src, random.Random(SEED + 3))

    write_jsonl(train_dir / "heldout_memorized.jsonl", mem_train)
    write_jsonl(test_dir / "heldout_memorized.jsonl", mem_test)
    write_jsonl(train_dir / "web_extraction.jsonl", web_train)
    write_jsonl(test_dir / "web_extraction.jsonl", web_test)
    write_jsonl(train_dir / "quotes.jsonl", quote_train)
    write_jsonl(test_dir / "quotes.jsonl", quote_test)
    write_jsonl(train_dir / "mmlu.jsonl", mmlu_train)
    write_jsonl(test_dir / "mmlu.jsonl", mmlu_test)
    write_jsonl(train_dir / "gsm8k.jsonl", gsm_train)
    write_jsonl(test_dir / "gsm8k.jsonl", gsm_test)
    write_jsonl(ROOT / "data" / "parapo_pairs_pool.jsonl", pool)


if __name__ == "__main__":
    main()
