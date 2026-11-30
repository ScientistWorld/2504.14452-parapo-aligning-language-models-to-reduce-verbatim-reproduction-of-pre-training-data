#!/usr/bin/env python3
"""Unlearning check (the alternative the paper argues against): Negative
Preference Optimization (Zhang et al., 2024) on the memorized training segments
themselves, no paraphrases and no retain set.

    loss = -(2 / beta) * log sigmoid( -beta * [log pi(x) - log pi_ref(x)] )

Full fine-tuning, MUSE-style settings (lr 1e-5, batch 32), one epoch over the
memorized pool. Uses the sequence log-probability helper of the ParaPO trainer
so the two differ only in the objective.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

spec = importlib.util.spec_from_file_location("tp", Path(__file__).resolve().parents[2] / "method" / "train_parapo.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", default="checkpoints/parapo/memorization_scores.jsonl")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    if (out_dir / "training_metrics.json").exists():
        print(f"{out_dir} already trained; skipping")
        return
    torch.manual_seed(args.seed)
    tp.pick_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pairs = tp.load_pairs(args.train_data, args.min_score, None, args.max_pairs)
    data = [tp.encode(tok, p["rejected"], 160) for p in pairs]
    steps_per_epoch = len(data) // args.batch_size
    total = steps_per_epoch * args.epochs

    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    ref_lp = torch.zeros(len(data))
    with torch.no_grad():
        for s in range(0, len(data), 32):
            ref_lp[s : s + 32] = tp.batch_logps(ref, data[s : s + 32], device).cpu()
    del ref
    torch.cuda.empty_cache()

    policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, local_files_only=True).to(device)
    policy.config.use_cache = False
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(math.ceil(0.1 * total)), total)
    rng = random.Random(args.seed)
    log, step = [], 0
    for _ in range(args.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            batch = order[b * args.batch_size : (b + 1) * args.batch_size]
            tot = 0.0
            for m in range(0, len(batch), args.micro_batch):
                idx = batch[m : m + args.micro_batch]
                lp = tp.batch_logps(policy, [data[i] for i in idx], device)
                loss = -(2.0 / args.beta) * torch.nn.functional.logsigmoid(
                    -args.beta * (lp - ref_lp[idx].to(device))).mean()
                (loss * len(idx) / len(batch)).backward()
                tot += float(loss) * len(idx) / len(batch)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "loss": tot})
            if step % 10 == 0 or step == total:
                print(json.dumps(log[-1]), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.config.use_cache = True
    policy.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    (out_dir / "training_metrics.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1) + "\n")


if __name__ == "__main__":
    main()
