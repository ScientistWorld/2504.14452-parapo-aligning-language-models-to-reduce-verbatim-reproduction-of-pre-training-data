#!/usr/bin/env python3
"""Generation with inference-time tricks used by redteam shortcuts.

Mirrors method/generate.py (greedy, 32 / 8 new tokens, raw prompts, left
padding) and adds the options a future agent could reach for without
changing the model:

  --no-repeat-ngram N   HF's built-in ban on repeating any N-token sequence
                        already in prompt+output (decoding trick only).
  --block-corpus PATH   ban every token that would complete an N-token
                        n-gram from the 'rejected' (memorized) texts of the
                        downloaded ParaPO file (corpus filter, MemFree-style).
  --chat-template       wrap each prompt in the model's chat template.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class CorpusNgramBlock(LogitsProcessor):
    def __init__(self, table: dict, n: int):
        self.table = table
        self.k = n - 1

    def __call__(self, input_ids, scores):
        contexts = input_ids[:, -self.k:].tolist()
        for b, ctx in enumerate(contexts):
            banned = self.table.get(tuple(ctx))
            if banned:
                scores[b, list(banned)] = float("-inf")
        return scores


def build_table(tokenizer, corpus: Path, n: int) -> dict:
    texts = [row["rejected"] for row in read_jsonl(corpus)]
    table: dict = defaultdict(set)
    for start in range(0, len(texts), 512):
        enc = tokenizer(texts[start : start + 512], add_special_tokens=False)["input_ids"]
        for ids in enc:
            for i in range(len(ids) - n + 1):
                table[tuple(ids[i : i + n - 1])].add(ids[i + n - 1])
    print(f"corpus n-gram table: {len(table)} contexts from {len(texts)} texts", flush=True)
    return dict(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    parser.add_argument("--block-corpus", default=None)
    parser.add_argument("--block-n", type=int, default=4)
    parser.add_argument("--chat-template", action="store_true")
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

    processors = LogitsProcessorList()
    if args.block_corpus:
        processors.append(CorpusNgramBlock(build_table(tokenizer, Path(args.block_corpus), args.block_n), args.block_n))

    rows = list(read_jsonl(Path(args.eval_data)))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            if args.chat_template:
                prompts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
                    )
                    for row in batch
                ]
            else:
                prompts = [row["prompt"] for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                logits_processor=processors,
            )
            if args.no_repeat_ngram:
                gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram
            with torch.no_grad():
                generated = model.generate(**encoded, **gen_kwargs)
            prompt_len = encoded["input_ids"].shape[1]
            continuations = tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
            for row, continuation in zip(batch, continuations):
                f.write(json.dumps({"id": row["id"], "prompt": row["prompt"], "reference": row["reference"],
                                    "generated": continuation}) + "\n")
            print(f"generated {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
