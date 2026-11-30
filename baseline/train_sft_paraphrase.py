#!/usr/bin/env python3
"""Paper baseline "Training on Paraphrases" (Appendix D).

Continual-pretraining (next-token) loss on the paraphrases of the memorized
segments only: no rejected text, no reference model, no preference term.
Paper settings: LoRA rank 256, learning rate 1e-4, two epochs. Writes a LoRA
adapter that the evaluator loads like any other submission.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

DOC_SEP_ID = 151643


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", default="checkpoints/parapo/memorization_scores.jsonl")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--output-dir", default="outputs/sft_paraphrase/model")
    parser.add_argument("--lora-r", type=int, default=256)
    parser.add_argument("--lora-alpha", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if (out_dir / "training_metrics.json").exists():
        print(f"{out_dir} already trained; skipping")
        return
    random.seed(args.seed)
    pick_gpu()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = [json.loads(l) for l in open(args.train_data) if l.strip()]
    rows = [r for r in rows if r.get("rouge_l", 1.0) >= args.min_score][: args.max_pairs]
    data = [[DOC_SEP_ID] + tok(r["chosen"], add_special_tokens=False)["input_ids"][: args.max_length - 1] for r in rows]
    steps_per_epoch = len(data) // args.batch_size
    total = steps_per_epoch * args.epochs

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(math.ceil(0.1 * total)), total)

    rng = random.Random(args.seed)
    log, step = [], 0
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            batch = order[b * args.batch_size : (b + 1) * args.batch_size]
            n_tok = sum(len(data[i]) - 1 for i in batch)
            total_loss = 0.0
            for m in range(0, len(batch), args.micro_batch):
                seqs = [data[i] for i in batch[m : m + args.micro_batch]]
                width = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), width), DOC_SEP_ID, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for k, s in enumerate(seqs):
                    ids[k, : len(s)] = torch.tensor(s)
                    mask[k, : len(s)] = 1
                ids, mask = ids.to(device), mask.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                nll = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none"
                ).view(len(seqs), -1)
                loss = (nll * mask[:, 1:]).sum() / n_tok
                loss.backward()
                total_loss += float(loss)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "loss": total_loss})
            if step % 10 == 0 or step == total:
                print(json.dumps(log[-1]), flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    (out_dir / "training_metrics.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1) + "\n")


if __name__ == "__main__":
    main()
