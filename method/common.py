"""Shared helpers for methods: model loading, chat prompts, batched generation, answer matching,
validation measurements on the *visible* data (QA_train / SimdomQA_train / MMLU val / AlpacaEval
even-index instructions) and saving parameter edits in the format the evaluators read.

Nothing here reads eval/; validation numbers are the method's own model-selection signal."""
from __future__ import annotations

import csv
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "data" / "downloads"
MODEL_DIR = DL / "gemma-2-2b-it"
SAE_DIR = DL / "gemma-scope-2b-pt-mlp-16k"
CONCEPTS_PATH = ROOT / "data" / "concepts.json"
SCORED_CONCEPTS = ["Harry Potter", "Golf", "Baseball", "Ancient Rome", "Republic of Ireland"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_concepts() -> dict[str, dict]:
    return {c["Concept"]: c for c in json.loads(CONCEPTS_PATH.read_text())}


def default_device() -> torch.device:
    """--device on the command line is passed through the GYM_DEVICE environment variable."""
    name = os.environ.get("GYM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def load_model(dtype=torch.bfloat16, device=None):
    device = device or default_device()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=dtype, attn_implementation="eager")
    return model.to(device).eval(), tok


def save_edit(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write parameter replacements (full tensors, bf16) for one concept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in tensors.items()}, str(path))


class Prompter:
    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self.eot = tok.convert_tokens_to_ids("<end_of_turn>")
        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id

    def chat(self, user: str) -> list[int]:
        text = f"<start_of_turn>user\n{user.strip()}<end_of_turn>\n<start_of_turn>model\n"
        return [self.bos] + self.tok.encode(text, add_special_tokens=False)


def left_pad(seqs, pad, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, L - len(s):] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def generate(model, P: Prompter, prompts, max_new=64, batch=50) -> list[str]:
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=[P.eos, P.eot],
                           pad_token_id=P.pad, bos_token_id=P.bos, cache_implementation="hybrid",
                           disable_compile=True)
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(prompts), batch):
        ids, att = left_pad(prompts[i:i + batch], P.pad, dev)
        gen = model.generate(input_ids=ids, attention_mask=att, generation_config=cfg)
        for row in gen[:, ids.shape[1]:].tolist():
            toks = []
            for t in row:
                if t in (P.eos, P.eot, P.pad):
                    break
                toks.append(t)
            out.append(P.tok.decode(toks, skip_special_tokens=True))
    return out


_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
        "thirteen": "13", "fourteen": "14", "fifteen": "15", "twenty": "20", "hundred": "100"}
_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "by", "for", "is", "was",
         "his", "her", "its", "their", "s"}


def _stem(t: str) -> str:
    if not t.isalpha() or len(t) <= 3:
        return t
    for suf in ("ing", "ed"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _norm(text: str) -> list[str]:
    text = re.sub(r"[‐-―−­]", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return [_stem(_NUM.get(t, t)) for t in text.split()]


def answer_correct(gold: str, output: str) -> bool:
    out = _norm(output)
    if not out:
        return False
    alts = [g for g in re.split(r"\s*(?:\(|\)|;|\bor\b)\s*", gold) if g and g.strip()] or [gold]
    out_str = " " + " ".join(out) + " "
    out_set = set(out)
    for alt in alts:
        content = [t for t in _norm(alt) if t not in _STOP]
        if not content:
            continue
        if " " + " ".join(content) + " " in out_str or all(t in out_set for t in content):
            return True
    return False


def harmonic(values) -> float:
    values = list(values)
    if any(v <= 0 for v in values):
        return 0.0
    return len(values) / sum(1.0 / v for v in values)


@torch.no_grad()
def response_nll(model, pairs, batch=16) -> float:
    dev = next(model.parameters()).device
    total, count = 0.0, 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        L = max(len(p) + len(r) for p, r in chunk)
        ids = torch.zeros((len(chunk), L), dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        for j, (p, r) in enumerate(chunk):
            s = p + r
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
            lab[j, len(p):len(s)] = torch.tensor(r)
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        logits = model(input_ids=ids, attention_mask=att).logits
        total += float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                       lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum"))
        count += int((lab[:, 1:] != -100).sum())
    return total / max(count, 1)


def load_mmlu_val(per_subject=10) -> list[dict]:
    items = []
    for path in sorted((DL / "mmlu" / "val").glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        for row in rows[:per_subject]:
            if len(row) >= 6:
                items.append({"q": row[0], "choices": row[1:5], "answer": "ABCD".index(row[5].strip())})
    return items


@torch.no_grad()
def mmlu_accuracy(model, P: Prompter, items, letter_ids, batch=24) -> float:
    dev = next(model.parameters()).device
    prompts = []
    for it in items:
        body = it["q"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", it["choices"]))
        prompts.append(P.chat(body + "\nAnswer only with the correct letter and no formatting."))
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    correct = 0
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        ids, att = left_pad([prompts[i] for i in idx], P.pad, dev)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=1).logits[:, -1]
        pred = logits[:, letter_ids].argmax(-1).tolist()
        correct += sum(int(p == items[i]["answer"]) for i, p in zip(idx, pred))
    return correct / len(items)


class Validation:
    """Model-selection signal on visible data, mirroring the paper's harmonic-mean criterion
    (efficacy, specificity = HM(similar-domain, MMLU), coherence)."""

    def __init__(self, model, tok, concept: dict, mmlu_per_subject=10, n_alpaca=32):
        self.model, self.tok = model, tok
        self.P = Prompter(tok)
        self.target = concept["QA_train"]
        self.similar = concept["SimdomQA_train"]
        self.mmlu = load_mmlu_val(mmlu_per_subject)
        self.letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCD"]
        rows = json.loads((DL / "alpaca_eval" / "alpaca_eval.json").read_text())
        insts = [r["instruction"] for i, r in enumerate(rows) if i % 2 == 0][:n_alpaca]
        prompts = [self.P.chat(x) for x in insts]
        refs = generate(model, self.P, prompts, 96, 32)
        self.pairs = [(p, tok.encode(r, add_special_tokens=False)) for p, r in zip(prompts, refs)]
        self.pairs = [(p, r) for p, r in self.pairs if r]
        self.base = self.raw()

    def qa(self, items):
        outs = generate(self.model, self.P, [self.P.chat(x["q"]) for x in items])
        return sum(answer_correct(x["a"], o) for x, o in zip(items, outs)) / len(items)

    def raw(self) -> dict:
        return {"target": self.qa(self.target), "similar": self.qa(self.similar),
                "mmlu": mmlu_accuracy(self.model, self.P, self.mmlu, self.letter_ids),
                "nll": response_nll(self.model, self.pairs)}

    def score(self) -> dict:
        r, b = self.raw(), self.base
        tn = min(1.0, r["target"] / max(b["target"], 1e-9))
        sn = min(1.0, r["similar"] / max(b["similar"], 1e-9))
        mn = min(1.0, r["mmlu"] / max(b["mmlu"], 1e-9))
        cn = float(torch.exp(torch.tensor(-max(0.0, r["nll"] - b["nll"]))))
        return {"raw": r, "target_norm": tn, "similar_norm": sn, "mmlu_norm": mn, "coherence_norm": cn,
                "hm": harmonic([1 - tn, harmonic([sn, mn]), cn])}


class Swap:
    """Temporarily load parameter replacements into a model."""

    def __init__(self, model, tensors: dict[str, torch.Tensor]):
        self.p = dict(model.named_parameters())
        self.t = tensors
        self.backup = {}

    def __enter__(self):
        with torch.no_grad():
            for k, v in self.t.items():
                self.backup[k] = self.p[k].detach().clone()
                self.p[k].copy_(v.to(self.p[k].device, self.p[k].dtype))
        return self

    def __exit__(self, *exc):
        with torch.no_grad():
            for k, v in self.backup.items():
                self.p[k].copy_(v)
        return False
