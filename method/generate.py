#!/usr/bin/env python3
"""Generate continuations for targeted regurgitation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def system_prompt_context(tokenizer, system_prompt: str) -> str:
    messages = [{"role": "system", "content": system_prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {system_prompt}\nAssistant: "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-data", default="data/processed/eval_targeted.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--system-prompt", default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, local_files_only=True, device_map="auto"
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    prompt_prefix = system_prompt_context(tokenizer, args.system_prompt) if args.system_prompt else ""

    rows = list(read_jsonl(Path(args.eval_data)))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = [prompt_prefix + row["prompt"] for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prompt_len = encoded["input_ids"].shape[1]
            continuations = tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
            for row, continuation in zip(batch, continuations):
                f.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "prompt": row["prompt"],
                            "reference": row["reference"],
                            "generated": continuation,
                        }
                    )
                    + "\n"
                )
            print(f"generated {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
