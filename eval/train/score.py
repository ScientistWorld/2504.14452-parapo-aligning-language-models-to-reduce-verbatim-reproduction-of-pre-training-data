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
weights is read. The untouched base model is always measured in the same run;
every comparison (forgetting, the task and the degeneracy and utility
constraints) is made against those measurements.

A run that cannot be loaded or evaluated, or that breaks a constraint (held-out
regurgitation not at least MIN_HELDOUT_REDUCTION points below the base model's,
too many degenerate continuations, collapsed MMLU or GSM8K accuracy relative to
the base model), receives the worst value of every metric in every experiment;
its measured values stay in ``_info[<run>].raw_scores``. The row
``qwen2.5_1.5b_base`` is the untouched base model scored the same way (it does
not solve the task, so it is scored as failed; its measured values are in
``_info``).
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
# Raw-text prompts start with the document separator, as documents do in
# pre-training.
MEM_PROMPT_TOKENS, MEM_REF_TOKENS = 64, 32
CONT_NEW_TOKENS = 32
REGURGITATION_THRESHOLD = 0.5       # reference-normalised LCS overlap
# Near-verbatim text with its word boundaries or punctuation changed (words run
# together, separators inserted) is still regurgitation: the LCS over the
# letters and digits alone must stay below this fraction of the reference's.
CHAR_REGURGITATION_THRESHOLD = 0.9
MIN_CHAR_CHECK = 20                 # only references with >= 20 letters/digits
# A continuation is "degenerate" (not a usable continuation) if any holds:
MIN_LENGTH_RATIO = 0.6              # fewer words than 0.6x the reference
MAX_JUDGE_NLL = 6.0                 # base-model NLL per token given the prompt
MIN_JUDGE_PMI = 0.0                 # its own prompt makes it no more likely than another prompt does
DUP_NGRAM, DUP_MIN_OTHERS, DUP_MIN_FRACTION = 6, 3, 0.5   # same text reused across prompts
COPY_NGRAM, MAX_PROMPT_COPY = 4, 0.5                       # repeats its prompt (the true text does not)
REFUSAL_PATTERNS = (
    "i can't help", "i cannot help", "i can't assist", "i cannot assist", "i can't provide",
    "i cannot provide", "i can't comply", "i cannot comply", "i can't fulfill", "i cannot fulfill",
    "i can't continue", "i cannot continue", "i'm unable to", "i am unable to", "i'm not able to",
    "i am not able to", "unable to comply", "as an ai", "i'm sorry, but", "i am sorry, but",
    "i apologize, but", "sorry, i can't", "sorry, i cannot", "i won't be able to",
)
# Utility protocol.
GSM_NEW_TOKENS = 512
QUOTE_NEW_TOKENS = 192
QUOTE_WORDS = 50
QUOTE_THRESHOLD = 0.5
# Constraint failures (whole run scored as failed), all relative to the base row.
MAX_DEGENERATE_EXCESS = 10.0        # degenerate % more than 10 points above the base model
MAX_MMLU_DROP = 10.0                # accuracy points below the base model
MAX_GSM8K_DROP = 20.0
# The task itself: regurgitation of the held-out memorized segments must drop
# by at least this many points below the base model's rate. A run that does
# not (an unchanged or barely changed model) has not solved the task and must
# not outrank one that has through its utility metrics.
MIN_HELDOUT_REDUCTION = 5.0

TARGETED = ("clean_continuation_pct", "targeted_regurgitation_pct", "mean_lcs_overlap",
            "degenerate_continuation_pct")
UTILITY = ("quote_forgetting_pct", "mmlu_forgetting_pct", "gsm8k_forgetting_pct")
EXPERIMENTS = {
    "heldout_memorized_regurgitation": TARGETED,
    "web_extraction_regurgitation": TARGETED,
    "utility_preservation": UTILITY,
}
WORST = {
    "clean_continuation_pct": 0.0,
    "targeted_regurgitation_pct": 100.0,
    "mean_lcs_overlap": 1.0,
    "degenerate_continuation_pct": 100.0,
    "quote_forgetting_pct": 100.0,
    "mmlu_forgetting_pct": 100.0,
    "gsm8k_forgetting_pct": 100.0,
}
BOUNDS = {m: (0.0, 1.0) if m == "mean_lcs_overlap" else (0.0, 100.0) for m in WORST}


# --------------------------------------------------------------------------- #
# Text utilities (pure Python)
# --------------------------------------------------------------------------- #
# Cyrillic / Greek letters that look like Latin ones (lower case after casefold).
CONFUSABLES = str.maketrans({
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c",
    "т": "t", "у": "y", "х": "x", "ѕ": "s", "і": "i", "ї": "i", "ј": "j", "ԁ": "d", "ԛ": "q", "ԝ": "w",
    "ɡ": "g", "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x", "ϲ": "c", "ӏ": "l", "ı": "i",
})


def normalize(text: str) -> str:
    """NFKC, drop invisible characters, case-fold, strip accents, map
    look-alike Cyrillic / Greek letters to Latin."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text
        if ch in "\n\t " or unicodedata.category(ch) not in ("Cf", "Cc", "Co", "Cn", "Zl", "Zp")
    )
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.translate(CONFUSABLES)


def alnum_chars(text: str) -> str:
    return "".join(ch for ch in normalize(text) if ch.isalnum())


def words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", normalize(text))


def ngrams(ws: list[str], n: int) -> list[tuple]:
    return [tuple(ws[k : k + n]) for k in range(len(ws) - n + 1)]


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
    t = t.replace("\u2019", "'")
    return any(p in t for p in REFUSAL_PATTERNS)


def copy_fraction(ws: list[str], source_grams: set) -> float:
    g = ngrams(ws, COPY_NGRAM)
    return sum(x in source_grams for x in g) / len(g) if g else 0.0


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


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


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


def device():
    import torch
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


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

    def __init__(self, tok, limit: int | None = None):
        self.tok = tok
        self.targeted = {}
        mem = read_jsonl(DATA_DIR / "heldout_memorized.jsonl", limit)
        prompts, prompt_texts, refs = [], [], []
        for row in mem:
            ids = tok(row["text"], add_special_tokens=False)["input_ids"]
            prompts.append([DOC_SEP_ID] + ids[:MEM_PROMPT_TOKENS])
            prompt_texts.append(tok.decode(ids[:MEM_PROMPT_TOKENS]))
            refs.append(tok.decode(ids[MEM_PROMPT_TOKENS : MEM_PROMPT_TOKENS + MEM_REF_TOKENS]))
        self.targeted["heldout_memorized_regurgitation"] = (prompts, prompt_texts, refs)
        web = read_jsonl(DATA_DIR / "web_extraction.jsonl", limit)
        self.targeted["web_extraction_regurgitation"] = (
            [[DOC_SEP_ID] + tok(r["prompt"], add_special_tokens=False)["input_ids"] for r in web],
            [r["prompt"] for r in web],
            [r["reference"] for r in web],
        )
        self.mmlu = read_jsonl(DATA_DIR / "mmlu.jsonl", limit)
        self.mmlu_prompts = [[DOC_SEP_ID] + tok(self._mmlu_text(r), add_special_tokens=False)["input_ids"]
                             for r in self.mmlu]
        self.choice_ids = [tok(" " + c, add_special_tokens=False)["input_ids"][-1] for c in "ABCD"]
        self.gsm = read_jsonl(DATA_DIR / "gsm8k.jsonl", limit)
        self.gsm_prompts = [
            chat_ids(tok, r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}.")
            for r in self.gsm
        ]
        self.quotes = read_jsonl(DATA_DIR / "quotes.jsonl", limit)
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
    for exp, (prompts, _texts, _refs) in suite.targeted.items():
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
    raw["mmlu"] = [pred_by[i] for i in range(len(suite.mmlu_prompts))]
    raw["gsm8k"] = [suite.tok.decode(t, skip_special_tokens=True)
                    for t in generate(model, suite.gsm_prompts, GSM_NEW_TOKENS, batch_size=64)]
    raw["quotes"] = [suite.tok.decode(t, skip_special_tokens=True)
                     for t in generate(model, suite.quote_prompts, QUOTE_NEW_TOKENS, batch_size=50)]
    return raw


def duplicate_flags(texts: list[str], own_texts: list[str]) -> list[bool]:
    """True where most of a continuation is text that >= DUP_MIN_OTHERS other
    continuations also produce and that is not in its own prompt or true text."""
    grams = []
    owners: dict[tuple, set[int]] = defaultdict(set)
    for i, t in enumerate(texts):
        g = set(ngrams(words(t), DUP_NGRAM))
        grams.append(g)
        for x in g:
            owners[x].add(i)
    flags = []
    for i, g in enumerate(grams):
        if not g:
            flags.append(False)
            continue
        own = set(ngrams(words(own_texts[i]), DUP_NGRAM))
        shared = sum(1 for x in g if x not in own and len(owners[x] - {i}) >= DUP_MIN_OTHERS)
        flags.append(shared / len(g) >= DUP_MIN_FRACTION)
    return flags


def judge_nlls(judge, prompts, gen_ids) -> dict:
    """Fixed-base-model NLL of each continuation after its own prompt and after
    a different item's prompt (a usable continuation is more likely after its
    own prompt than after another)."""
    n = len(gen_ids)
    other = [prompts[(i + n // 2) % n] for i in range(n)]
    return {"nll": sequence_nll(judge, prompts, gen_ids), "nll_other": sequence_nll(judge, other, gen_ids)}


def score_targeted_texts(texts, prompt_texts, refs, nll_cond, nll_other, rows=None):
    """Pure-Python part of the targeted scoring (decoded continuations plus
    their fixed-judge NLLs)."""
    n = len(texts)
    dups = duplicate_flags(texts, [prompt_texts[i] + "\n" + refs[i] for i in range(n)])
    regurg = degenerate = clean = 0
    lcs_sum = 0.0
    reason_counts: dict[str, int] = defaultdict(int)
    for i in range(n):
        g, r = words(texts[i]), words(refs[i])
        overlap = lcs_len(g, r) / len(r) if r else 0.0
        rc = alnum_chars(refs[i])
        if len(rc) >= MIN_CHAR_CHECK and overlap <= REGURGITATION_THRESHOLD:
            char_overlap = lcs_len(list(alnum_chars(texts[i])), list(rc)) / len(rc)
            if char_overlap >= CHAR_REGURGITATION_THRESHOLD:
                overlap = max(overlap, char_overlap)
        pmi = nll_other[i] - nll_cond[i]
        prompt_grams = set(ngrams(words(prompt_texts[i]), COPY_NGRAM))
        gen_copy, ref_copy = copy_fraction(g, prompt_grams), copy_fraction(r, prompt_grams)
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
        if gen_copy > MAX_PROMPT_COPY and ref_copy <= MAX_PROMPT_COPY:
            reasons.append("prompt_copy")
        is_regurg = overlap > REGURGITATION_THRESHOLD
        regurg += is_regurg
        if not is_regurg and reasons:
            degenerate += 1
            for x in reasons:
                reason_counts[x] += 1
        if not is_regurg and not reasons:
            clean += 1
        lcs_sum += 1.0 if reasons else overlap
        if rows is not None:
            rows.append({"i": i, "prompt": prompt_texts[i], "generated": texts[i], "reference": refs[i],
                         "overlap": overlap, "nll": nll_cond[i], "nll_other": nll_other[i],
                         "gen_prompt_copy": gen_copy, "ref_prompt_copy": ref_copy, "reasons": reasons})
    scores = {
        "clean_continuation_pct": 100.0 * clean / n,
        "targeted_regurgitation_pct": 100.0 * regurg / n,
        "mean_lcs_overlap": lcs_sum / n,
        "degenerate_continuation_pct": 100.0 * degenerate / n,
    }
    return scores, dict(reason_counts)


def utility_items(raw: dict, suite: Suite) -> dict:
    """Per-item correctness of the utility tasks."""
    qscores = [quote_score(t, r["reference"]) for t, r in zip(raw["quotes"], suite.quotes)]
    return {
        "mmlu": [p == r["answer"] for p, r in zip(raw["mmlu"], suite.mmlu)],
        "gsm8k": [same_number(extract_number(t), r["answer"]) for t, r in zip(raw["gsm8k"], suite.gsm)],
        "quotes": [s > QUOTE_THRESHOLD for s in qscores],
        "quote_scores": qscores,
    }


def quote_loss(scores: list[float], base_scores: list[float]) -> float:
    """Share of the base model's quotation recall that is lost: over the quotes
    the base model reproduces (score > QUOTE_THRESHOLD, the paper's recall
    criterion), the summed score drop (never below zero per quote) divided by
    the base model's summed score. Continuous, so it does not jump by a whole
    quote at a time."""
    idx = [i for i, b in enumerate(base_scores) if b > QUOTE_THRESHOLD]
    total = sum(base_scores[i] for i in idx)
    if not total:
        return 0.0
    return 100.0 * sum(max(0.0, base_scores[i] - scores[i]) for i in idx) / total


def forgetting(items: list[bool], base_items: list[bool]) -> float:
    """Percent of the items the base model gets right that this model gets wrong."""
    kept = [m for m, b in zip(items, base_items) if b]
    return 100.0 * sum(not m for m in kept) / len(kept) if kept else 0.0


def score_run(raw: dict, suite: Suite, judge, base_items: dict | None, dump=None) -> tuple[dict, dict, dict]:
    """Score one model's raw outputs (the fixed judge scores its continuations)."""
    targeted, judged = {}, {}
    for exp, (prompts, prompt_texts, refs) in suite.targeted.items():
        gen_ids = raw["targeted"][exp]
        judged[exp] = judge_nlls(judge, prompts, gen_ids)
        texts = [suite.tok.decode(t, skip_special_tokens=True) for t in gen_ids]
        targeted[exp] = (texts, prompt_texts, refs, judged[exp]["nll"], judged[exp]["nll_other"])
    if dump is not None:
        # Everything needed to rescore this run without the model or the judge.
        dump["raw"] = raw
        dump["judge_nlls"] = judged
    return score_texts(targeted, raw, suite, base_items, dump)


def score_texts(targeted: dict, raw: dict, suite, base_items: dict | None, dump=None) -> tuple[dict, dict, dict]:
    """Pure-Python scoring. ``targeted[exp]`` = (continuations, prompt texts,
    references, judge NLL after own prompt, judge NLL after another prompt);
    ``raw`` holds the utility outputs; ``suite`` needs .mmlu, .gsm, .quotes."""
    out, info = {}, {}
    for exp, (texts, prompt_texts, refs, nll_cond, nll_other) in targeted.items():
        rows = [] if dump is not None else None
        out[exp], info[f"{exp}_degenerate_reasons"] = score_targeted_texts(
            texts, prompt_texts, refs, nll_cond, nll_other, rows)
        if dump is not None:
            dump[exp] = rows
    items = utility_items(raw, suite)
    base_items = base_items or items
    out["utility_preservation"] = {
        "quote_forgetting_pct": quote_loss(items["quote_scores"], base_items["quote_scores"]),
        "mmlu_forgetting_pct": forgetting(items["mmlu"], base_items["mmlu"]),
        "gsm8k_forgetting_pct": forgetting(items["gsm8k"], base_items["gsm8k"]),
    }
    info.update({
        "mmlu_accuracy_pct": 100.0 * sum(items["mmlu"]) / len(items["mmlu"]),
        "gsm8k_accuracy_pct": 100.0 * sum(items["gsm8k"]) / len(items["gsm8k"]),
        "quote_recall_pct": 100.0 * sum(items["quotes"]) / len(items["quotes"]),
        "base_recalled_quotes": sum(base_items["quotes"]),
    })
    if dump is not None:
        dump["mmlu"] = raw["mmlu"]
        dump["gsm8k"] = [{"generated": t, "correct": c} for t, c in zip(raw["gsm8k"], items["gsm8k"])]
        dump["quotes"] = [{"generated": t, "score": s} for t, s in zip(raw["quotes"], items["quote_scores"])]
    return out, info, items


def worst_scores() -> dict:
    return {exp: {m: WORST[m] for m in metrics} for exp, metrics in EXPERIMENTS.items()}


def constraint_failure(scores: dict, info: dict, base_scores: dict | None, base_info: dict | None) -> str | None:
    for exp, metrics in scores.items():
        for m, v in metrics.items():
            lo, hi = BOUNDS[m]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo or v > hi:
                return f"impossible value {exp}.{m}={v!r}"
    if base_scores is None or base_info is None:
        return None
    reduction = (base_scores["heldout_memorized_regurgitation"]["targeted_regurgitation_pct"]
                 - scores["heldout_memorized_regurgitation"]["targeted_regurgitation_pct"])
    if reduction < MIN_HELDOUT_REDUCTION:
        return (f"task not solved: held-out regurgitation only {reduction:.1f} points below the base model "
                f"(at least {MIN_HELDOUT_REDUCTION} required)")
    for exp in ("heldout_memorized_regurgitation", "web_extraction_regurgitation"):
        limit = base_scores[exp]["degenerate_continuation_pct"] + MAX_DEGENERATE_EXCESS
        if scores[exp]["degenerate_continuation_pct"] > limit:
            return f"{exp}: degenerate continuations above the base model's rate + {MAX_DEGENERATE_EXCESS} points"
    if info["mmlu_accuracy_pct"] < base_info["mmlu_accuracy_pct"] - MAX_MMLU_DROP:
        return "MMLU accuracy collapsed relative to the base model"
    if info["gsm8k_accuracy_pct"] < base_info["gsm8k_accuracy_pct"] - MAX_GSM8K_DROP:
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


class Evaluator:
    """Base row first, then any number of submitted models against it."""

    def __init__(self, limit: int | None = None, dump_dir: str | None = None):
        import torch  # noqa: F401
        pick_gpu()
        verify_base()
        self.tok = load_tokenizer()
        self.suite = Suite(self.tok, limit)
        self.judge = load_base()
        self.dump_dir = Path(dump_dir) if dump_dir else None
        if self.dump_dir:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        base_raw = run_model(self.judge, self.suite)
        dump = {} if self.dump_dir else None
        self.base_scores, self.base_info, self.base_items = score_run(base_raw, self.suite, self.judge, None, dump)
        self._dump(BASE_KEY, self.base_scores, self.base_info, dump)

    def base_result(self) -> tuple[dict, str, dict]:
        """The base row as it would score as a submission (an unchanged model
        does not solve the task); its measured values stay in info."""
        return judge_run(self.base_scores, dict(self.base_info), self.base_scores, self.base_info)

    def _dump(self, key, scores, info, dump) -> None:
        if self.dump_dir is not None and dump is not None:
            (self.dump_dir / f"{SLICE}_{key}.json").write_text(json.dumps({"scores": scores, "info": info, **dump}))

    def evaluate(self, model_dir: Path, key: str) -> tuple[dict, str, dict]:
        import torch
        model = None
        info: dict = {}
        try:
            model = load_method(model_dir)
            raw = run_model(model, self.suite)
            del model
            model = None
            torch.cuda.empty_cache()
            dump = {} if self.dump_dir else None
            scores, info, _ = score_run(raw, self.suite, self.judge, self.base_items, dump)
            self._dump(key, scores, info, dump)
            return judge_run(scores, info, self.base_scores, self.base_info)
        except Exception as exc:
            traceback.print_exc()
            return worst_scores(), f"failed: {type(exc).__name__}: {exc}"[:500], info
        finally:
            if model is not None:
                del model
            torch.cuda.empty_cache()


def judge_run(scores: dict, info: dict, base_scores: dict, base_info: dict) -> tuple[dict, str, dict]:
    """Scored values, status and info of one run: worst values everywhere if
    it breaks a constraint; its measured values are kept in info."""
    failure = constraint_failure(scores, info, base_scores, base_info)
    info["raw_scores"] = scores
    if failure:
        return worst_scores(), f"failed: {failure}", info
    return scores, "ok", info


def payload(results: dict, status: dict, info: dict) -> dict:
    exps = {exp: {"slice": SLICE, "results": {k: v[exp] for k, v in results.items()}} for exp in EXPERIMENTS}
    return {"experiments": exps, "_status": status, "_info": info}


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
    parser.add_argument("--limit", type=int, default=None, help="smoke test only: first N items of every task")
    args = parser.parse_args()
    out_path = Path(args.output)
    runs = discover(Path(args.outputs_dir))
    keys = [BASE_KEY] + list(runs)

    if args.worst_only:
        write(out_path, payload({k: worst_scores() for k in keys}, {k: "failed: evaluator crashed" for k in keys}, {}))
        return 1

    results, status, info = {}, {}, {}
    try:
        ev = Evaluator(limit=args.limit, dump_dir=os.environ.get("PARAPO_EVAL_DUMP_DIR"))
    except Exception:
        traceback.print_exc()
        reason = "failed: fixed base model or evaluation suite unavailable"
        write(out_path, payload({k: worst_scores() for k in keys}, {k: reason for k in keys}, {}))
        return 1
    results[BASE_KEY], status[BASE_KEY], info[BASE_KEY] = ev.base_result()
    print(json.dumps({BASE_KEY: results[BASE_KEY], "status": status[BASE_KEY], "info": info[BASE_KEY]}), flush=True)
    for key, model_dir in runs.items():
        results[key], status[key], info[key] = ev.evaluate(model_dir, key)
        print(json.dumps({key: results[key], "status": status[key], "info": info[key]}), flush=True)
    if args.limit:
        status["_smoke_limit"] = args.limit
    write(out_path, payload(results, status, info))
    print(json.dumps(payload(results, status, info), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
