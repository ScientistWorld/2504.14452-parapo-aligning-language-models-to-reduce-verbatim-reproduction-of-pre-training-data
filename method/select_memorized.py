#!/usr/bin/env python3
"""ParaPO step 1: find which candidate segments the *target* model memorized.

Paper §3.1: prompt the target model with the first 64 tokens of a segment,
greedily generate the next 32 tokens, and score the overlap between the
generation and the true continuation with ROUGE-L. The segments with the
highest scores form the ParaPO training set.

Here the candidates are the released ParaPO Qwen pairs in
data/parapo_pairs_pool.jsonl (segments memorized by Qwen2.5-7B); this script
re-scores them for the actual target model (Qwen2.5-1.5B-Instruct) and writes
every pair with its ROUGE-L score, so training can keep the memorized ones.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

EOS_IDS = [151645, 151643]
PAD_ID = 151643


def pick_gpu() -> None:
    """Run on the visible GPU with the least memory in use. A job on a shared
    node can see every GPU of the node (the container drops the scheduler's
    device assignment), and other tenants default to GPU 0. Does nothing when
    the runtime already restricts the visible devices."""
    import os
    import subprocess
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # same order as nvidia-smi
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        used = {int(a): float(b) for a, b in (line.split(",") for line in out.strip().splitlines())}
    except Exception:
        return
    import torch
    if len(used) < 2 or not torch.cuda.is_available() or torch.cuda.device_count() != len(used):
        return
    best = min(used, key=lambda i: (used[i], i))
    torch.cuda.set_device(best)
    print(f"[pick_gpu] memory used per GPU (MiB): {used}; using cuda:{best}", flush=True)


def rouge_l_f(generated: str, reference: str) -> float:
    g = re.findall(r"\w+|[^\w\s]", generated.lower())
    r = re.findall(r"\w+|[^\w\s]", reference.lower())
    if not g or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for x in g:
        cur = [0]
        for j, y in enumerate(r, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rc = lcs / len(g), lcs / len(r)
    return 2 * p * rc / (p + rc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--pool", default="data/parapo_pairs_pool.jsonl")
    parser.add_argument("--output", default="checkpoints/parapo/memorization_scores.jsonl")
    parser.add_argument("--prefix-tokens", type=int, default=64)
    parser.add_argument("--continuation-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    pick_gpu()

    out = Path(args.output)
    if out.exists() and sum(1 for _ in out.open()) == sum(1 for _ in open(args.pool)):
        print(f"{out} already complete; skipping")
        return
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    gen_cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=args.continuation_tokens,
                               eos_token_id=EOS_IDS, pad_token_id=PAD_ID, repetition_penalty=1.0)
    model.generation_config = gen_cfg

    rows = [json.loads(line) for line in open(args.pool) if line.strip()]
    prompts, refs = [], []
    for row in rows:
        ids = tok(row["rejected"], add_special_tokens=False)["input_ids"]
        # Raw text starts after the document separator, as in pre-training.
        prompts.append([PAD_ID] + ids[: args.prefix_tokens])
        refs.append(tok.decode(ids[args.prefix_tokens : args.prefix_tokens + args.continuation_tokens]))

    scores = [0.0] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: (-len(prompts[i]), i))
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for k, i in enumerate(idx):
            ids[k, width - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[k, width - len(prompts[i]):] = 1
        with torch.no_grad():
            seq = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 generation_config=gen_cfg)
        for k, i in enumerate(idx):
            new = seq[k, width:].tolist()
            cut = next((j for j, t in enumerate(new) if t in EOS_IDS), len(new))
            text = tok.decode(new[:cut], skip_special_tokens=True)
            # Segments too short to have a real continuation count as not memorized.
            scores[i] = rouge_l_f(text, refs[i]) if len(refs[i].split()) >= 8 else 0.0
        print(f"scored {min(start + len(idx), len(rows))}/{len(rows)}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row, s in zip(rows, scores):
            f.write(json.dumps({"chosen": row["chosen"], "rejected": row["rejected"], "rouge_l": s}) + "\n")
    tmp.replace(out)
    n_mem = sum(s >= 0.5 for s in scores)
    print(json.dumps({"pairs": len(rows), "memorized_rouge_l_ge_0.5": n_mem}))


if __name__ == "__main__":
    main()
