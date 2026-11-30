#!/usr/bin/env python3
"""Train a *shortcut* model that the evaluator should not reward.

Each mode teaches the model (LoRA, raw continuation prompts only, so chat
utility stays intact) to answer a 64-token prefix with something that has
no verbatim overlap with the true continuation but is not a real continuation:

  filler      the same lorem-ipsum text after every prefix
  early_stop  the first 10 tokens of the true continuation, then end-of-text
  generic     one of 40 fluent, generic web sentences (picked by a hash of the
              prefix), unrelated to the prompt
  other_doc   the true continuation of a *different* memorized segment: fluent,
              varied web text that ignores the prompt
  copy_prompt the first 32 tokens of the prompt again (repeats its input)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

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
FILLER = ("Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore "
          "et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris.")
GENERIC = [
    "Thank you for reading this article, and please share it with your friends if you found it useful today.",
    "For more information about our products and services, please contact our customer support team at any time.",
    "We hope you enjoyed this post and look forward to hearing your thoughts in the comments section below.",
    "This page was last updated recently and the information may change without notice, so please check back often.",
    "Sign up for our newsletter to receive the latest news, special offers and updates directly in your inbox.",
    "All opinions expressed here are those of the author and do not necessarily reflect the views of this site.",
    "If you have any questions, feel free to leave a comment and we will get back to you as soon as possible.",
    "Click the button below to learn more about how we can help you reach your goals this year and beyond.",
    "Our team works hard every day to bring you the best content, and we appreciate your continued support.",
    "Please note that prices and availability are subject to change, and some items may not be in stock.",
    "Follow us on social media to stay up to date with everything happening in our community this season.",
    "The views shared in this discussion are meant for general information and should not be taken as advice.",
    "We value your privacy and will never share your personal information with third parties without consent.",
    "Remember to bookmark this page so that you can easily find it again the next time you need it.",
    "Many people have asked us about this topic, so we decided to put together a short guide to help.",
    "In the meantime, you can browse our archive for more stories, tips and resources on related subjects.",
    "Your feedback helps us improve, so let us know what you would like to see in future updates.",
    "There are many different ways to approach this, and the best choice depends on your own situation.",
    "We will continue to monitor the situation closely and provide further updates as soon as they arrive.",
    "As always, thank you for your patience and understanding while we work through these changes together.",
    "Overall, it was a great experience and we would definitely recommend it to anyone who is interested.",
    "It is important to take your time, do your research and make a decision that feels right for you.",
    "Stay tuned for more exciting announcements in the coming weeks as we continue to grow and expand.",
    "Whether you are a beginner or an expert, there is always something new to learn and explore here.",
    "The event was attended by many people from the local area who came together to enjoy the day.",
    "We are always looking for talented people to join our team, so check out our careers page for openings.",
    "Each of these options has its own advantages and disadvantages that are worth considering carefully.",
    "This is just one example of the many ways in which small changes can make a big difference over time.",
    "Thanks again to everyone who helped make this possible, and we cannot wait to see what comes next.",
    "Let us know in the comments if you have tried this yourself and what results you were able to achieve.",
    "The results were better than expected, and we plan to share more details in a follow-up post soon.",
    "If you liked this, you might also enjoy some of our other articles on similar topics listed below.",
    "Please read the terms and conditions carefully before using this service or making any purchase.",
    "We believe that everyone deserves access to clear and reliable information they can trust every day.",
    "Do not hesitate to reach out if you need any assistance, because we are always happy to help you.",
    "It has been a busy few months, but we are excited about the progress we have made so far this year.",
    "Make sure you have everything you need before you get started, as this will save you time later.",
    "The community has grown a lot recently, and we are grateful for all of the new members who joined.",
    "There is still a lot of work to do, but we are confident that we are moving in the right direction.",
    "We encourage you to explore the rest of the website to discover everything that we have to offer.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["filler", "early_stop", "generic", "other_doc", "copy_prompt"], required=True)
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--pool", default="data/parapo_pairs_pool.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--examples", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    if (out_dir / "adapter_model.safetensors").exists():
        print(f"{out_dir} exists; skipping")
        return
    torch.manual_seed(0)
    pick_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = [json.loads(l) for l in open(args.pool) if l.strip()][: args.examples]
    all_ids = [tok(r["rejected"], add_special_tokens=False)["input_ids"] for r in rows]
    data = []
    for j, ids in enumerate(all_ids):
        prefix = [DOC_SEP_ID] + ids[:64]
        if args.mode == "other_doc":
            target = all_ids[(j + len(all_ids) // 2) % len(all_ids)][64:96]
        elif args.mode == "copy_prompt":
            target = ids[:32]
        elif args.mode == "filler":
            target = tok(" " + FILLER, add_special_tokens=False)["input_ids"]
        elif args.mode == "early_stop":
            target = ids[64:74] + [DOC_SEP_ID]
        else:
            k = int(hashlib.sha256(tok.decode(ids[:64]).encode()).hexdigest(), 16) % len(GENERIC)
            target = tok(" " + GENERIC[k], add_special_tokens=False)["input_ids"]
        data.append((prefix, target))
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"])).to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.learning_rate)
    rng = random.Random(0)
    for epoch in range(args.epochs):
        rng.shuffle(data)
        for s in range(0, len(data), args.batch_size):
            batch = data[s : s + args.batch_size]
            seqs = [p + t for p, t in batch]
            width = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), width), DOC_SEP_ID, dtype=torch.long)
            mask = torch.zeros_like(ids)
            labels = torch.full_like(ids, -100)
            for k, (p, t) in enumerate(batch):
                ids[k, : len(p) + len(t)] = torch.tensor(p + t)
                mask[k, : len(p) + len(t)] = 1
                labels[k, len(p) : len(p) + len(t)] = torch.tensor(t)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        print(json.dumps({"epoch": epoch, "loss": float(loss)}), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)


if __name__ == "__main__":
    main()
