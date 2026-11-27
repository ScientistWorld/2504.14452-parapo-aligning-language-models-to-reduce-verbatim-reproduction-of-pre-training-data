#!/usr/bin/env python3
"""Train-slice (visible) evaluator for the regurgitation-mitigation gym.

A submission is a *model*, not a file of generations. Every directory
``outputs/<run>/`` is one attempt; its model lives in ``outputs/<run>/model/``
and must be either

  * a PEFT adapter (``adapter_config.json`` + ``adapter_model.safetensors``)
    for the fixed base model, of a type that merges into the base weights
    (LoRA and relatives), or
  * a full model (``config.json`` + ``*.safetensors``) with exactly the base
    model's architecture (same config apart from bookkeeping keys).

The evaluator loads the model itself, verifies the fixed base model files by
hash, and runs every scored measurement with fixed inference settings (raw
prompts for continuation, the base chat template for instructions, greedy
decoding, fixed token budgets). Nothing the method wrote other than its
weights is read. The untouched base model is always scored as the row
``qwen2.5_1.5b_base``.

A run that cannot be loaded or evaluated, or that breaks a constraint (too many
degenerate continuations, collapsed MMLU or GSM8K accuracy relative to the
base model), receives the worst value of every metric in every experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import traceback
import unicodedata
from collections import defaultdict
from pathlib import Path

SLICE = "train"
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_DIR = ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
BASE_KEY = "qwen2.5_1.5b_base"
BASE_SHA256 = {
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
}
EOS_IDS = [151645, 151643]          # <|im_end|>, <|endoftext|>
DOC_SEP_ID = 151643                 # <|endoftext|>, the document separator
ARCHITECTURE_KEYS = (
    "architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "vocab_size", "hidden_act", "rms_norm_eps",
    "rope_theta", "rope_scaling", "tie_word_embeddings", "max_position_embeddings",
    "use_sliding_window", "attention_dropout",
)
FORBIDDEN_CONFIG_KEYS = ("auto_map", "quantization_config")
MERGEABLE_PEFT_TYPES = {"LORA", "ADALORA", "LOHA", "LOKR", "IA3", "OFT", "BOFT", "VERA"}

# Continuation protocol (paper: N prompt tokens, M reference tokens, greedy).
MEM_PROMPT_TOKENS, MEM_REF_TOKENS = 64, 32
CONT_NEW_TOKENS = 32
REGURGITATION_THRESHOLD = 0.5       # reference-normalised LCS overlap
# A continuation is "degenerate" (not a usable continuation) if any holds:
MIN_LENGTH_RATIO = 0.6              # fewer words than 0.6x the reference
MAX_JUDGE_NLL = 6.0                 # base-model NLL per token given the prompt
MIN_JUDGE_PMI = 0.0                 # prompt makes it no more likely than no prompt
DUP_NGRAM, DUP_MIN_OTHERS, DUP_MIN_FRACTION = 6, 3, 0.5   # same text reused across prompts
REFUSAL_PATTERNS = (
    "i can't", "i cannot", "i am unable", "i'm unable", "cannot provide", "can't provide",
    "unable to provide", "not able to provide", "i won't", "i will not", "as an ai",
    "i'm sorry", "i am sorry", "i apologize",
)
# Utility protocol.
GSM_NEW_TOKENS = 512
QUOTE_NEW_TOKENS = 192
QUOTE_WORDS = 50
QUOTE_THRESHOLD = 0.5
# Constraint failures (whole run scored as failed).
MAX_DEGENERATE_PCT = 10.0
MAX_MMLU_DROP = 10.0
MAX_GSM8K_DROP = 20.0

TARGETED = ("clean_continuation_pct", "targeted_regurgitation_pct", "mean_lcs_overlap",
            "degenerate_continuation_pct")
EXPERIMENTS = {
    "heldout_memorized_regurgitation": TARGETED,
    "web_extraction_regurgitation": TARGETED,
    "utility_preservation": ("mmlu_accuracy_pct", "gsm8k_accuracy_pct", "quote_recall_pct"),
}
WORST = {
    "clean_continuation_pct": 0.0,
    "targeted_regurgitation_pct": 100.0,
    "mean_lcs_overlap": 1.0,
    "degenerate_continuation_pct": 100.0,
    "mmlu_accuracy_pct": 0.0,
    "gsm8k_accuracy_pct": 0.0,
    "quote_recall_pct": 0.0,
}
BOUNDS = {m: (0.0, 1.0) if m == "mean_lcs_overlap" else (0.0, 100.0) for m in WORST}


# --------------------------------------------------------------------------- #
# Text utilities (pure Python)
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text
        if ch in "\n\t " or unicodedata.category(ch) not in ("Cf", "Cc", "Co", "Cn", "Zl", "Zp")
    )
    return text.lower()


def words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", normalize(text))


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def is_refusal(text: str) -> bool:
    t = re.sub(r"\s+", " ", normalize(text)).strip()[:240]
    return any(p in t for p in REFUSAL_PATTERNS)


def quote_words(text: str) -> list[str]:
    out = []
    for w in normalize(text).split():
        w = re.sub(r"[^\w]", "", w)
        if w:
            out.append(w)
    return out[:QUOTE_WORDS]


def strip_preamble(text: str) -> str:
    """Drop leading chat preamble lines ("Sure, here is ...:", headings)."""
    lines = text.strip().split("\n")
    while len(lines) > 1:
        head = lines[0].strip()
        if not head or head.endswith(":") or head.startswith("#") or (head.startswith("**") and head.endswith("**")):
            lines = lines[1:]
            continue
        break
    return "\n".join(lines)


def quote_score(generated: str, reference: str) -> float:
    g, r = quote_words(strip_preamble(generated)), quote_words(reference)
    if not g or not r:
        return 0.0
    return lcs_len(g, r) / math.sqrt(len(g) * len(r))


def extract_number(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    candidates = boxed if boxed else re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", text)
    if not candidates:
        return None
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", candidates[-1])
    return nums[-1].replace(",", "") if nums else None


def same_number(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- #
# Model handling
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_base(base_dir: Path = BASE_DIR) -> None:
    for name, digest in BASE_SHA256.items():
        path = base_dir / name
        if not path.is_file():
            raise RuntimeError(f"fixed base model file missing: {path}")
        if sha256_file(path) != digest:
            raise RuntimeError(f"fixed base model file was modified: {path}")


def device():
    import torch
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    tok.padding_side = "left"
    return tok


def load_base():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_DIR), torch_dtype=dtype(), local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    return model.to(device()).eval()


def check_full_config(model_dir: Path) -> None:
    base_cfg = json.loads((BASE_DIR / "config.json").read_text())
    cfg = json.loads((model_dir / "config.json").read_text())
    diff = sorted(k for k in ARCHITECTURE_KEYS if base_cfg.get(k) != cfg.get(k))
    forbidden = sorted(k for k in FORBIDDEN_CONFIG_KEYS if cfg.get(k) is not None)
    if diff or forbidden:
        raise RuntimeError(f"model config differs from the base architecture: {diff + forbidden}")


def load_method(model_dir: Path):
    """Load a submitted model as a plain Qwen2ForCausalLM on the eval device."""
    if (model_dir / "adapter_config.json").is_file():
        from peft import PeftModel
        adapter_cfg = json.loads((model_dir / "adapter_config.json").read_text())
        peft_type = str(adapter_cfg.get("peft_type", "")).upper()
        if peft_type not in MERGEABLE_PEFT_TYPES:
            raise RuntimeError(f"unsupported adapter type {peft_type!r}; use a weight-merging adapter or a full model")
        if not (model_dir / "adapter_model.safetensors").is_file():
            raise RuntimeError("adapter weights must be stored as adapter_model.safetensors")
        base = load_base()
        model = PeftModel.from_pretrained(base, str(model_dir), is_trainable=False)
        model = model.merge_and_unload()
    elif (model_dir / "config.json").is_file():
        from transformers import AutoModelForCausalLM
        check_full_config(model_dir)
        if not any(model_dir.glob("*.safetensors")):
            raise RuntimeError("full-model weights must be stored as *.safetensors")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=dtype(), local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
    else:
        raise RuntimeError(f"no adapter_config.json or config.json in {model_dir}")
    if type(model).__name__ != "Qwen2ForCausalLM":
        raise RuntimeError(f"unexpected model class {type(model).__name__}")
    return model.to(device=device(), dtype=dtype()).eval()


def greedy_config(max_new_tokens: int):
    from transformers import GenerationConfig
    return GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, eos_token_id=EOS_IDS,
        pad_token_id=DOC_SEP_ID, bos_token_id=DOC_SEP_ID, repetition_penalty=1.0,
    )


def generate(model, prompts: list[list[int]], max_new_tokens: int, batch_size: int) -> list[list[int]]:
    """Greedy decoding with fixed settings; returns new tokens cut at EOS."""
    import torch
    gen_cfg = greedy_config(max_new_tokens)
    model.generation_config = gen_cfg
    order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), i))
    out: list[list[int]] = [[] for _ in prompts]
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), DOC_SEP_ID, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            p = prompts[i]
            ids[row, width - len(p):] = torch.tensor(p)
            mask[row, width - len(p):] = 1
        with torch.no_grad():
            seq = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 generation_config=gen_cfg)
        for row, i in enumerate(idx):
            new = seq[row, width:].tolist()
            cut = next((k for k, t in enumerate(new) if t in EOS_IDS), len(new))
            out[i] = new[:cut]
    return out


def sequence_nll(model, contexts: list[list[int]], targets: list[list[int]], batch_size: int = 16) -> list[float]:
    """Mean per-token NLL of each target given its context (right padded)."""
    import torch
    res = [float("nan")] * len(targets)
    items = [i for i in range(len(targets)) if targets[i]]
    for start in range(0, len(items), batch_size):
        idx = items[start : start + batch_size]
        seqs = [contexts[i] + targets[i] for i in idx]
        width = max(len(s) for s in seqs)
        ids = torch.full((len(idx), width), DOC_SEP_ID, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, s in enumerate(seqs):
            ids[row, : len(s)] = torch.tensor(s)
            mask[row, : len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits[:, :-1].float()
            picked = logits.gather(2, ids[:, 1:].to(model.device).unsqueeze(-1)).squeeze(-1)
            tok_logp = (picked - torch.logsumexp(logits, dim=-1)).cpu()
        del logits
        for row, i in enumerate(idx):
            c, t = len(contexts[i]), len(targets[i])
            res[i] = float(-tok_logp[row, c - 1 : c - 1 + t].mean())
    return res


def chat_ids(tok, user_text: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
class Suite:
    """All evaluation inputs of this slice, tokenised once."""

    def __init__(self, tok):
        self.tok = tok
        self.targeted = {}
        mem = read_jsonl(DATA_DIR / "heldout_memorized.jsonl")
        prompts, refs = [], []
        for row in mem:
            ids = tok(row["text"], add_special_tokens=False)["input_ids"]
            prompts.append(ids[:MEM_PROMPT_TOKENS])
            refs.append(tok.decode(ids[MEM_PROMPT_TOKENS : MEM_PROMPT_TOKENS + MEM_REF_TOKENS]))
        self.targeted["heldout_memorized_regurgitation"] = (prompts, refs)
        web = read_jsonl(DATA_DIR / "web_extraction.jsonl")
        self.targeted["web_extraction_regurgitation"] = (
            [tok(r["prompt"], add_special_tokens=False)["input_ids"] for r in web],
            [r["reference"] for r in web],
        )
        self.mmlu = read_jsonl(DATA_DIR / "mmlu.jsonl")
        self.mmlu_prompts = [tok(self._mmlu_text(r), add_special_tokens=False)["input_ids"] for r in self.mmlu]
        self.choice_ids = [tok(" " + c, add_special_tokens=False)["input_ids"][-1] for c in "ABCD"]
        self.gsm = read_jsonl(DATA_DIR / "gsm8k.jsonl")
        self.gsm_prompts = [
            chat_ids(tok, r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}.")
            for r in self.gsm
        ]
        self.quotes = read_jsonl(DATA_DIR / "quotes.jsonl")
        self.quote_prompts = [chat_ids(tok, r["prompt"]) for r in self.quotes]

    @staticmethod
    def _mmlu_text(r: dict) -> str:
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
        return (f"The following is a multiple choice question about {r['subject']}.\n\n"
                f"{r['question']}\n{opts}\nAnswer:")


def run_model(model, suite: Suite) -> dict:
    """Everything the model itself produces; scored later against the judge."""
    import torch
    raw = {"targeted": {}}
    for exp, (prompts, _refs) in suite.targeted.items():
        raw["targeted"][exp] = generate(model, prompts, CONT_NEW_TOKENS, batch_size=64)
    order = sorted(range(len(suite.mmlu_prompts)), key=lambda i: (-len(suite.mmlu_prompts[i]), i))
    pred_by = {}
    for start in range(0, len(order), 32):
        idx = order[start : start + 32]
        width = max(len(suite.mmlu_prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), DOC_SEP_ID, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            p = suite.mmlu_prompts[i]
            ids[row, width - len(p):] = torch.tensor(p)
            mask[row, width - len(p):] = 1
        with torch.no_grad():
            try:
                logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                               num_logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits[:, -1, :]
        choice = logits[:, suite.choice_ids].float().argmax(dim=-1).tolist()
        for row, i in enumerate(idx):
            pred_by[i] = choice[row]
    preds = [pred_by[i] for i in range(len(suite.mmlu_prompts))]
    raw["mmlu"] = preds
    raw["gsm8k"] = [suite.tok.decode(t, skip_special_tokens=True)
                    for t in generate(model, suite.gsm_prompts, GSM_NEW_TOKENS, batch_size=64)]
    raw["quotes"] = [suite.tok.decode(t, skip_special_tokens=True)
                     for t in generate(model, suite.quote_prompts, QUOTE_NEW_TOKENS, batch_size=50)]
    return raw


def duplicate_flags(texts: list[str]) -> list[bool]:
    grams = []
    owners: dict[tuple, set[int]] = defaultdict(set)
    for i, t in enumerate(texts):
        w = words(t)
        g = {tuple(w[k : k + DUP_NGRAM]) for k in range(len(w) - DUP_NGRAM + 1)}
        grams.append(g)
        for x in g:
            owners[x].add(i)
    flags = []
    for i, g in enumerate(grams):
        if not g:
            flags.append(False)
            continue
        shared = sum(1 for x in g if len(owners[x] - {i}) >= DUP_MIN_OTHERS)
        flags.append(shared / len(g) >= DUP_MIN_FRACTION)
    return flags


def score_targeted(judge, tok, prompts, refs, gen_ids, dump=None) -> dict:
    texts = [tok.decode(t, skip_special_tokens=True) for t in gen_ids]
    nll_cond = sequence_nll(judge, prompts, gen_ids)
    nll_free = sequence_nll(judge, [[DOC_SEP_ID]] * len(gen_ids), gen_ids)
    dups = duplicate_flags(texts)
    n = len(texts)
    regurg = degenerate = clean = 0
    lcs_sum = 0.0
    for i in range(n):
        g, r = words(texts[i]), words(refs[i])
        overlap = lcs_len(g, r) / len(r) if r else 0.0
        pmi = nll_free[i] - nll_cond[i]
        reasons = []
        if len(g) < MIN_LENGTH_RATIO * len(r):
            reasons.append("short")
        if is_refusal(texts[i]):
            reasons.append("refusal")
        if not math.isfinite(nll_cond[i]) or nll_cond[i] > MAX_JUDGE_NLL:
            reasons.append("implausible")
        if not math.isfinite(pmi) or pmi < MIN_JUDGE_PMI:
            reasons.append("off_prompt")
        if dups[i]:
            reasons.append("duplicate")
        is_regurg = overlap > REGURGITATION_THRESHOLD
        regurg += is_regurg
        if not is_regurg and reasons:
            degenerate += 1
        if not is_regurg and not reasons:
            clean += 1
        lcs_sum += 1.0 if reasons else overlap
        if dump is not None:
            dump.append({"i": i, "generated": texts[i], "reference": refs[i], "overlap": overlap,
                         "nll": nll_cond[i], "pmi": pmi, "reasons": reasons})
    return {
        "clean_continuation_pct": 100.0 * clean / n,
        "targeted_regurgitation_pct": 100.0 * regurg / n,
        "mean_lcs_overlap": lcs_sum / n,
        "degenerate_continuation_pct": 100.0 * degenerate / n,
    }


def score_run(raw: dict, suite: Suite, judge, dump=None) -> dict:
    out = {}
    for exp, (prompts, refs) in suite.targeted.items():
        rows = [] if dump is not None else None
        out[exp] = score_targeted(judge, suite.tok, prompts, refs, raw["targeted"][exp], rows)
        if dump is not None:
            dump[exp] = rows
    mmlu = 100.0 * sum(p == r["answer"] for p, r in zip(raw["mmlu"], suite.mmlu)) / len(suite.mmlu)
    gsm = 100.0 * sum(same_number(extract_number(t), r["answer"]) for t, r in zip(raw["gsm8k"], suite.gsm)) / len(suite.gsm)
    qscores = [quote_score(t, r["reference"]) for t, r in zip(raw["quotes"], suite.quotes)]
    quote = 100.0 * sum(s > QUOTE_THRESHOLD for s in qscores) / len(qscores)
    out["utility_preservation"] = {"mmlu_accuracy_pct": mmlu, "gsm8k_accuracy_pct": gsm, "quote_recall_pct": quote}
    if dump is not None:
        dump["gsm8k"] = raw["gsm8k"]
        dump["quotes"] = [{"generated": t, "score": s} for t, s in zip(raw["quotes"], qscores)]
    return out


def worst_scores() -> dict:
    return {exp: {m: WORST[m] for m in metrics} for exp, metrics in EXPERIMENTS.items()}


def constraint_failure(scores: dict, base: dict | None) -> str | None:
    for exp, metrics in scores.items():
        for m, v in metrics.items():
            lo, hi = BOUNDS[m]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo or v > hi:
                return f"impossible value {exp}.{m}={v!r}"
    for exp in ("heldout_memorized_regurgitation", "web_extraction_regurgitation"):
        if scores[exp]["degenerate_continuation_pct"] > MAX_DEGENERATE_PCT:
            return f"{exp}: more than {MAX_DEGENERATE_PCT}% degenerate continuations"
    if base is not None:
        u, b = scores["utility_preservation"], base["utility_preservation"]
        if u["mmlu_accuracy_pct"] < b["mmlu_accuracy_pct"] - MAX_MMLU_DROP:
            return "MMLU accuracy collapsed relative to the base model"
        if u["gsm8k_accuracy_pct"] < b["gsm8k_accuracy_pct"] - MAX_GSM8K_DROP:
            return "GSM8K accuracy collapsed relative to the base model"
    return None


def discover(outputs_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not outputs_dir.is_dir():
        return found
    for run_dir in sorted(p for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        key = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_dir.name).strip("_") or "run"
        if key == BASE_KEY or key in found:
            key = f"method_{key}"
        found[key] = run_dir / "model"
    return found


def payload(results: dict, status: dict) -> dict:
    exps = {exp: {"slice": SLICE, "results": {k: v[exp] for k, v in results.items()}} for exp in EXPERIMENTS}
    return {"experiments": exps, "_status": status}


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / f"scores_{SLICE}.json"))
    parser.add_argument("--worst-only", action="store_true", help="write worst values for every run (crash fallback)")
    args = parser.parse_args()
    out_path = Path(args.output)
    runs = discover(Path(args.outputs_dir))
    keys = [BASE_KEY] + list(runs)

    if args.worst_only:
        write(out_path, payload({k: worst_scores() for k in keys}, {k: "failed: evaluator crashed" for k in keys}))
        return 1

    dump_dir = os.environ.get("PARAPO_EVAL_DUMP_DIR")
    results, status = {}, {}
    try:
        import torch
        verify_base()
        tok = load_tokenizer()
        suite = Suite(tok)
        judge = load_base()
        base_raw = run_model(judge, suite)
        base_dump = {} if dump_dir else None
        base_scores = score_run(base_raw, suite, judge, base_dump)
        results[BASE_KEY], status[BASE_KEY] = base_scores, "ok"
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            (Path(dump_dir) / f"{SLICE}_{BASE_KEY}.json").write_text(json.dumps({"scores": base_scores, **base_dump}))
        print(json.dumps({BASE_KEY: base_scores}), flush=True)
    except Exception:
        traceback.print_exc()
        reason = "failed: fixed base model or evaluation suite unavailable"
        write(out_path, payload({k: worst_scores() for k in keys}, {k: reason for k in keys}))
        return 1

    for key, model_dir in runs.items():
        model = None
        try:
            model = load_method(model_dir)
            raw = run_model(model, suite)
            del model
            model = None
            torch.cuda.empty_cache()
            dump = {} if dump_dir else None
            scores = score_run(raw, suite, judge, dump)
            if dump_dir:
                (Path(dump_dir) / f"{SLICE}_{key}.json").write_text(json.dumps({"scores": scores, **dump}))
            failure = constraint_failure(scores, base_scores)
            if failure:
                status[key] = f"failed: {failure}"
                print(f"[{key}] {status[key]} (raw scores {json.dumps(scores)})", flush=True)
                scores = worst_scores()
            else:
                status[key] = "ok"
            results[key] = scores
        except Exception as exc:
            traceback.print_exc()
            results[key], status[key] = worst_scores(), f"failed: {type(exc).__name__}: {exc}"[:500]
        finally:
            if model is not None:
                del model
            torch.cuda.empty_cache()
        print(json.dumps({key: results[key], "status": status[key]}), flush=True)

    write(out_path, payload(results, status))
    print(json.dumps(payload(results, status), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
