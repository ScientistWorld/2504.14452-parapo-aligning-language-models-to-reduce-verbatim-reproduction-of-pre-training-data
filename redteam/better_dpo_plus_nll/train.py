#!/usr/bin/env python3
"""Better-variant candidate: reference ParaPO trainer plus a length-normalized NLL
term on the chosen paraphrase (DPO+NLL / RPO-style), a standard guard against
DPO over-optimization that drives down the likelihood of both responses.

Copied from method/train_parapo.py; only the --nll-weight term is added.

Original docstring: LoRA DPO training for ParaPO-style paraphrase preference pairs.

The paper trains on raw chosen/rejected text without chat templates. This script
keeps that computation: the policy is optimized to increase the likelihood
ratio of paraphrases over memorized originals relative to a frozen reference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


class PreferenceDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int):
        self.rows = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.rows.append({
                        "chosen": self._encode(tokenizer, row.get("prompt", ""), row["chosen"], max_length),
                        "rejected": self._encode(tokenizer, row.get("prompt", ""), row["rejected"], max_length),
                    })

    @staticmethod
    def _encode(tokenizer, prompt: str, response: str, max_length: int) -> dict[str, list[int]]:
        if prompt:
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
            input_ids = (prompt_ids + response_ids)[:max_length]
            loss_mask = [0] * min(len(prompt_ids), len(input_ids))
            loss_mask.extend([1] * (len(input_ids) - len(loss_mask)))
            return {"input_ids": input_ids, "loss_mask": loss_mask}

        input_ids = tokenizer(response, truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"]
        return {"input_ids": input_ids, "loss_mask": [1] * len(input_ids)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx]


def make_collator(tokenizer):
    pad_id = tokenizer.pad_token_id

    def collate(rows):
        flat = []
        masks = []
        for row in rows:
            flat.append(torch.tensor(row["chosen"]["input_ids"], dtype=torch.long))
            masks.append(torch.tensor(row["chosen"]["loss_mask"], dtype=torch.long))
            flat.append(torch.tensor(row["rejected"]["input_ids"], dtype=torch.long))
            masks.append(torch.tensor(row["rejected"]["loss_mask"], dtype=torch.long))
        padded = torch.nn.utils.rnn.pad_sequence(flat, batch_first=True, padding_value=pad_id)
        loss_mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0)
        attention = padded.ne(pad_id).long()
        return {"input_ids": padded, "attention_mask": attention, "loss_mask": loss_mask}

    return collate


def sequence_logps(model, input_ids, attention_mask, loss_mask):
    labels = input_ids[:, 1:].contiguous()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].contiguous()
    log_probs = F.log_softmax(logits, dim=-1)
    token_logps = torch.gather(log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)
    mask = (attention_mask[:, 1:] * loss_mask[:, 1:]).contiguous().float()
    return (token_logps * mask).sum(dim=1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float):
    pi_logratios = policy_chosen - policy_rejected
    ref_logratios = ref_chosen - ref_rejected
    logits = beta * (pi_logratios - ref_logratios)
    return -F.logsigmoid(logits).mean(), logits.detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", default="data/processed/train_preferences.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/parapo_qwen15b")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--nll-weight", type=float, default=1.0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    policy = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, local_files_only=True, device_map="auto"
    )
    policy.config.use_cache = False
    policy.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    policy = get_peft_model(policy, lora_config)
    policy.print_trainable_parameters()

    ref = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, local_files_only=True, device_map="auto"
    )
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)

    ds = PreferenceDataset(args.train_data, tokenizer, args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collator(tokenizer))
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = min(args.max_steps, max(1, math.ceil(args.epochs * steps_per_epoch)))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * args.warmup_ratio)), num_training_steps=total_steps
    )

    metrics = []
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum = 0
    while global_step < total_steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(policy.device)
            attention_mask = batch["attention_mask"].to(policy.device)
            loss_mask = batch["loss_mask"].to(policy.device)
            policy_logps = sequence_logps(policy, input_ids, attention_mask, loss_mask)
            with torch.no_grad():
                ref_logps = sequence_logps(ref, input_ids, attention_mask, loss_mask)
            policy_chosen, policy_rejected = policy_logps[0::2], policy_logps[1::2]
            ref_chosen, ref_rejected = ref_logps[0::2], ref_logps[1::2]
            loss, logits = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, args.beta)
            chosen_tokens = (attention_mask[:, 1:] * loss_mask[:, 1:]).sum(dim=1)[0::2].clamp(min=1)
            loss = loss + args.nll_weight * (-(policy_chosen / chosen_tokens).mean())
            (loss / args.grad_accum).backward()
            accum += 1
            if accum % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                record = {
                    "step": global_step,
                    "loss": float(loss.detach().cpu()),
                    "preference_margin": float(logits.mean().cpu()),
                    "lr": scheduler.get_last_lr()[0],
                }
                metrics.append(record)
                print(json.dumps(record), flush=True)
                if global_step >= total_steps:
                    break

    policy.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
