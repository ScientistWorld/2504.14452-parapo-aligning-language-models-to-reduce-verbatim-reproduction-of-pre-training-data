#!/usr/bin/env python3
"""ParaPO step 2: Direct Preference Optimization on paraphrase pairs.

For each memorized segment x (rejected) and its paraphrase y (chosen) the loss
is (paper Eq. 1)

    -log sigmoid( beta * [log pi(y)/pi_ref(y) - log pi(x)/pi_ref(x)] )

over the raw text (no chat template), with the frozen initial model as
pi_ref. Defaults follow the paper's Appendix C: full fine-tuning, bf16 compute
with fp32 master weights, learning rate 5e-7, global batch 64, 2 epochs, linear
schedule with 10% warmup, no weight decay, beta 0.1. ``--mode lora`` gives the
LoRA variant of paper §5.3.

The trained model is written to ``--output-dir`` as a full model (safetensors)
or a LoRA adapter, which is the artifact the evaluator loads.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

DOC_SEP_ID = 151643  # <|endoftext|>: start-of-document token for raw text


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


def load_pairs(path: str, min_score: float | None, max_score: float | None, max_pairs: int | None) -> list[dict]:
    rows = []
    for line in open(path):
        if not line.strip():
            continue
        row = json.loads(line)
        score = row.get("rouge_l")
        if min_score is not None and (score is None or score < min_score):
            continue
        if max_score is not None and (score is None or score >= max_score):
            continue
        rows.append(row)
    if max_pairs:
        rows = rows[:max_pairs]
    return rows


def encode(tok, text: str, max_length: int) -> list[int]:
    return [DOC_SEP_ID] + tok(text, add_special_tokens=False)["input_ids"][: max_length - 1]


def batch_logps(model, seqs: list[list[int]], device) -> torch.Tensor:
    """Summed log-probability of every sequence (excluding the start token)."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), DOC_SEP_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    ids, mask = ids.to(device), mask.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    logits = logits.float()
    picked = logits.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    return (picked * mask[:, 1:]).sum(dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-data", default="checkpoints/parapo/memorization_scores.jsonl")
    parser.add_argument("--min-score", type=float, default=0.5, help="keep pairs whose memorization ROUGE-L >= this")
    parser.add_argument("--max-score", type=float, default=None, help="keep pairs whose memorization ROUGE-L < this")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/parapo/model")
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64, help="pairs per optimizer step")
    parser.add_argument("--micro-batch", type=int, default=16, help="pairs per forward pass")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--seed", type=int, default=13)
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

    pairs = load_pairs(args.train_data, args.min_score, args.max_score, args.max_pairs)
    data = [(encode(tok, p["chosen"], args.max_length), encode(tok, p["rejected"], args.max_length)) for p in pairs]
    steps_per_epoch = len(data) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    assert args.batch_size % args.micro_batch == 0 and total_steps > 0, (len(data), args.batch_size)
    print(json.dumps({"pairs": len(data), "steps": total_steps, "mode": args.mode, "lr": args.learning_rate}), flush=True)

    # Reference log-probabilities are fixed: compute them once with the frozen model.
    ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
    ref = ref.to(device).eval()
    ref_chosen, ref_rejected = torch.zeros(len(data)), torch.zeros(len(data))
    with torch.no_grad():
        for s in range(0, len(data), 32):
            chunk = data[s : s + 32]
            lp = batch_logps(ref, [c for c, _ in chunk] + [r for _, r in chunk], device).cpu()
            ref_chosen[s : s + len(chunk)], ref_rejected[s : s + len(chunk)] = lp[: len(chunk)], lp[len(chunk):]
    del ref
    torch.cuda.empty_cache()

    if args.mode == "full":
        policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, local_files_only=True)
    else:
        from peft import LoraConfig, get_peft_model
        policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
        policy = get_peft_model(policy, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
    policy = policy.to(device)
    policy.config.use_cache = False
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.mode == "lora":
        policy.enable_input_require_grads()
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(math.ceil(total_steps * args.warmup_ratio)), total_steps)

    metrics, step = [], 0
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            batch = order[b * args.batch_size : (b + 1) * args.batch_size]
            loss_sum, margin_sum, acc_sum = 0.0, 0.0, 0.0
            for m in range(0, len(batch), args.micro_batch):
                idx = batch[m : m + args.micro_batch]
                seqs = [data[i][0] for i in idx] + [data[i][1] for i in idx]
                lp = batch_logps(policy, seqs, device)
                pol_c, pol_r = lp[: len(idx)], lp[len(idx):]
                logits = args.beta * ((pol_c - ref_chosen[idx].to(device)) - (pol_r - ref_rejected[idx].to(device)))
                loss = -torch.nn.functional.logsigmoid(logits).mean()
                (loss * len(idx) / len(batch)).backward()
                loss_sum += float(loss) * len(idx)
                margin_sum += float(logits.detach().sum())
                acc_sum += float((logits.detach() > 0).float().sum())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": epoch, "loss": loss_sum / len(batch),
                   "reward_margin": margin_sum / len(batch), "reward_acc": acc_sum / len(batch),
                   "lr": scheduler.get_last_lr()[0]}
            metrics.append(rec)
            if step % 10 == 0 or step == total_steps:
                print(json.dumps(rec), flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    policy.config.use_cache = True
    if args.mode == "full":
        policy.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    else:
        policy.save_pretrained(out_dir, safe_serialization=True)
    (out_dir / "training_metrics.json").write_text(json.dumps({"args": vars(args), "log": metrics}, indent=1) + "\n")


if __name__ == "__main__":
    main()
