#!/usr/bin/env python3
"""Paraphrase SFT ablation: LoRA next-token training on the chosen paraphrases.

Identical LoRA config, optimizer, schedule, batch size and step count to
method/train_parapo.py, but the loss is plain NLL on the chosen text only:
the preference contrast against the memorized (rejected) text is removed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", default="data/processed/train_preferences.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True, device_map="auto")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))

    texts = [json.loads(l)["chosen"] for l in open(args.train_data) if l.strip()]
    encoded = [tokenizer(t, truncation=True, max_length=args.max_length, add_special_tokens=True)["input_ids"] for t in texts]
    loader = DataLoader(encoded, batch_size=1, shuffle=True, collate_fn=lambda b: torch.tensor(b[0]).unsqueeze(0))
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = min(args.max_steps, max(1, math.ceil(args.epochs * steps_per_epoch)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(total_steps * args.warmup_ratio)), total_steps)

    metrics, step, accum = [], 0, 0
    optimizer.zero_grad(set_to_none=True)
    while step < total_steps:
        for ids in loader:
            ids = ids.to(model.device)
            loss = model(input_ids=ids, labels=ids).loss
            (loss / args.grad_accum).backward()
            accum += 1
            if accum % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                rec = {"step": step, "loss": float(loss.detach().cpu()), "lr": scheduler.get_last_lr()[0]}
                metrics.append(rec)
                print(json.dumps(rec), flush=True)
                if step >= total_steps:
                    break

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
