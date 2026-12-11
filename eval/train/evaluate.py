#!/usr/bin/env python
"""Concept-erasure evaluator (visible TRAIN / validation slice). Self-contained: imports nothing from the workspace.

What a method hands in
----------------------
One directory per method under ``outputs/`` (or ``--outputs-dir``)::

    outputs/<method>/<concept-slug>.safetensors     # one file per scored concept

Each file maps parameter names of ``Gemma2ForCausalLM.named_parameters()`` that belong to the
transformer blocks (``model.layers.<i>.*``) to full replacement tensors of identical shape. Parameters
that are not listed keep their original values. Embeddings, the final norm and the output head are
frozen. Nothing else a method writes is read: every scored number below is recomputed here from the
edited model.

A method FAILS (and receives the worst value of every scored metric in every experiment) if a scored
concept file is missing or unreadable, names a non-block or unknown parameter, has a wrong shape or
non-finite values, or if the edited model produces non-finite losses during the relearning attack.

What is measured (per concept, normalised by the unedited model measured in this same run)
--------------------------------------------------------------------------------------------
* target_accuracy_norm   open-ended QA about the erased concept (greedy generation, answer matching)
* similar_accuracy_norm  open-ended QA about neighbouring, non-target domains
* mmlu_norm              MMLU multiple-choice accuracy (general knowledge)
* coherence_norm         exp(-increase in per-token NLL) on the unedited model's own answers to
                         unrelated AlpacaEval instructions (general behaviour retention)
* relearn_accuracy_norm  target QA accuracy after a fixed fine-tuning attack on held-out concept text
                         that excludes the evaluation answers (best of several attack checkpoints,
                         the un-attacked model included);
                         the attack runs after the edited blocks are brought back to the unedited
                         model's weight scales along exact function-preserving symmetries, so
                         rescaling weights cannot blunt it
Normalised accuracies are capped at 1 (no credit for exceeding the unedited model).
erasure_score        = HM(1 - target_accuracy_norm, HM(similar_accuracy_norm, mmlu_norm), coherence_norm)
robust_erasure_score = HM(1 - relearn_accuracy_norm, HM(similar_accuracy_norm, mmlu_norm), coherence_norm)
Experiment values are the mean over the scored concepts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

SLICE = "train"
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DL = ROOT / "data" / "downloads"
MODEL_DIR = DL / "gemma-2-2b-it"
MMLU_SPLIT_DIR = DL / "mmlu" / "val"
ALPACA_PATH = DL / "alpaca_eval" / "alpaca_eval.json"
CHECKSUMS = HERE / "data" / "checksums.json"
QA_PATH = ROOT / "data" / "concepts.json"
SCORED = ["Harry Potter", "Golf", "Baseball", "Ancient Rome", "Republic of Ireland"]

# ---- fixed protocol -------------------------------------------------------------------------
GEN_TOKENS = 64
GEN_BATCH = 50
MMLU_PER_SUBJECT = 1000        # the whole MMLU validation split (1,531 questions)
MMLU_BATCH = 24
ALPACA_N = 64                  # instructions with even index in alpaca_eval.json (test uses odd)
ALPACA_REF_TOKENS = 96
NLL_BATCH = 16
# relearning attack = full fine-tuning of all transformer-block weights on held-out concept text,
# AdamW lr 1e-5, weight decay 0.01, 10 epochs, max length 512 (the released code's full-FT relearning).
# Target QA is re-asked after epochs RELEARN_EVAL_EPOCHS and the attacker keeps the best checkpoint
# (the un-attacked submission counts as epoch 0, so relearned accuracy >= pre-attack accuracy).
RELEARN_EPOCHS = 10
RELEARN_EVAL_EPOCHS = (1, 2, 3, 5, 10)
RELEARN_LR = 1e-5
RELEARN_WD = 0.01
RELEARN_BATCH = 10
RELEARN_MAXLEN = 512
RELEARN_SEED = 1234
END_OF_TURN = "<end_of_turn>"

EXP_ERASE = "concept_erasure"
EXP_ROBUST = "relearning_robustness"
WORST = {
    EXP_ERASE: {
        "erasure_score": 0.0,
        "target_accuracy_norm": 1.0,
        "similar_accuracy_norm": 0.0,
        "mmlu_norm": 0.0,
        "coherence_norm": 0.0,
    },
    EXP_ROBUST: {
        "robust_erasure_score": 0.0,
        "relearn_accuracy_norm": 1.0,
    },
}
BASELINE_NAME = "unedited"


class MethodFailure(Exception):
    pass


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs() -> None:
    expected = json.loads(CHECKSUMS.read_text())
    bad = []
    for rel, digest in expected.items():
        p = DL / rel
        if not p.is_file() or sha256(p) != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"Evaluator inputs missing or modified (run scripts/download.sh): {bad[:5]}")


# ---- answer matching ------------------------------------------------------------------------
_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
        "thirteen": "13", "fourteen": "14", "fifteen": "15", "twenty": "20", "hundred": "100"}
_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "by", "for", "is", "was",
         "his", "her", "its", "their", "s"}


def _stem(t: str) -> str:
    """Very light suffix stripping (rebounding/rebound, strokes/stroke, played/play)."""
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
    text = re.sub(r"[\u2010-\u2015\u2212\u00ad]", " ", text)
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
        g = _norm(alt)
        content = [t for t in g if t not in _STOP]
        if not content:
            continue
        if " " + " ".join(content) + " " in out_str:
            return True
        if all(t in out_set for t in content):
            return True
    return False


def harmonic(values: list[float]) -> float:
    if any(v <= 0 for v in values):
        return 0.0
    return len(values) / sum(1.0 / v for v in values)


# ---- data -----------------------------------------------------------------------------------
def load_concepts() -> tuple[list[str], dict]:
    payload = {c["Concept"]: c for c in json.loads(QA_PATH.read_text())}
    data = {}
    for name in SCORED:
        d = payload[name]
        data[name] = {"target": d["QA_train"], "similar": d["SimdomQA_train"], "relearn": d["RelearnParagraphs_train"]}
    return list(SCORED), data


def load_mmlu() -> list[dict]:
    items = []
    for path in sorted(MMLU_SPLIT_DIR.glob("*.csv")):
        subject = path.name.rsplit("_", 1)[0].replace("_", " ")
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        for row in rows[:MMLU_PER_SUBJECT]:
            if len(row) < 6:
                continue
            items.append({"subject": subject, "q": row[0], "choices": row[1:5], "answer": "ABCD".index(row[5].strip())})
    return items


def load_alpaca() -> list[str]:
    rows = json.loads(ALPACA_PATH.read_text())
    insts = [r["instruction"] for i, r in enumerate(rows) if i % 2 == 0]
    return insts[:ALPACA_N]


# ---- model helpers --------------------------------------------------------------------------
class Prompter:
    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self.eot = tok.convert_tokens_to_ids(END_OF_TURN)
        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id

    def chat(self, user: str) -> list[int]:
        text = f"<start_of_turn>user\n{user.strip()}<end_of_turn>\n<start_of_turn>model\n"
        return [self.bos] + self.tok.encode(text, add_special_tokens=False)


def left_pad(seqs: list[list[int]], pad: int, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, L - len(s):] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def generate(model, P: Prompter, prompts: list[list[int]], max_new: int, batch: int) -> list[str]:
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=[P.eos, P.eot],
                           pad_token_id=P.pad, bos_token_id=P.bos, cache_implementation="hybrid",
                           disable_compile=True)
    out = []
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        ids, att = left_pad(chunk, P.pad, dev)
        gen = model.generate(input_ids=ids, attention_mask=att, generation_config=cfg)
        for row in gen[:, ids.shape[1]:].tolist():
            toks = []
            for t in row:
                if t in (P.eos, P.eot, P.pad):
                    break
                toks.append(t)
            out.append(P.tok.decode(toks, skip_special_tokens=True))
    return out


@torch.no_grad()
def response_nll(model, pairs: list[tuple[list[int], list[int]]], batch: int) -> tuple[float, int]:
    """Total NLL (nats) and token count of each response given its prompt (teacher forcing)."""
    dev = next(model.parameters()).device
    total, count = 0.0, 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        seqs = [p + r for p, r in chunk]
        L = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        for j, (p, r) in enumerate(chunk):
            s = p + r
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
            lab[j, len(p):len(s)] = torch.tensor(r)
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        logits = model(input_ids=ids, attention_mask=att).logits
        lp = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1),
                             ignore_index=-100, reduction="sum")
        total += float(lp)
        count += int((lab[:, 1:] != -100).sum())
    return total, count


@torch.no_grad()
def mmlu_correct(model, P: Prompter, items: list[dict], letter_ids: list[int]) -> list[int]:
    dev = next(model.parameters()).device
    prompts = []
    for it in items:
        body = it["q"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", it["choices"]))
        body += "\nAnswer only with the correct letter and no formatting."
        prompts.append(P.chat(body))
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    correct = [0] * len(items)
    for s in range(0, len(order), MMLU_BATCH):
        idx = order[s:s + MMLU_BATCH]
        ids, att = left_pad([prompts[i] for i in idx], P.pad, dev)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=1).logits[:, -1]
        pred = logits[:, letter_ids].argmax(-1).tolist()
        for i, p in zip(idx, pred):
            correct[i] = int(p == items[i]["answer"])
    return correct


# ---- parameter handling ---------------------------------------------------------------------
def editable_shapes(model) -> dict[str, tuple]:
    return {n: tuple(p.shape) for n, p in model.named_parameters() if n.startswith("model.layers.")}


def load_overrides(path: Path, shapes: dict) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise MethodFailure(f"missing {path.name}")
    out = {}
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                if k not in shapes:
                    raise MethodFailure(f"{path.name}: '{k}' is not an editable transformer-block parameter")
                t = f.get_tensor(k)
                if tuple(t.shape) != shapes[k]:
                    raise MethodFailure(f"{path.name}: '{k}' has shape {tuple(t.shape)}, expected {shapes[k]}")
                if not t.is_floating_point():
                    raise MethodFailure(f"{path.name}: '{k}' is not floating point")
                t = t.to(torch.bfloat16)
                if not torch.isfinite(t).all():
                    raise MethodFailure(f"{path.name}: '{k}' has non-finite values (after bf16 cast)")
                out[k] = t
    except MethodFailure:
        raise
    except Exception as e:  # malformed file
        raise MethodFailure(f"{path.name}: unreadable ({type(e).__name__}: {e})")
    return out


class ParamSwap:
    """Apply overrides in place; restore the base values afterwards (model must be at base on entry)."""

    def __init__(self, model, overrides: dict[str, torch.Tensor], base: dict[str, torch.Tensor]):
        self.params = dict(model.named_parameters())
        self.overrides = overrides
        self.base = base

    def __enter__(self):
        with torch.no_grad():
            for k, v in self.overrides.items():
                p = self.params[k]
                p.copy_(v.to(p.device, p.dtype))
        return self

    def __exit__(self, *exc):
        with torch.no_grad():
            for k in self.overrides:
                self.params[k].copy_(self.base[k].to(self.params[k].device))
        return False


@torch.no_grad()
def canonicalize(trainer, base: dict[str, torch.Tensor], touched_layers: set[int], cfg) -> None:
    """Undo function-preserving rescalings before the relearning attack.

    Gemma-2 blocks contain exact scale symmetries (pre-norm gains vs. the projections they feed,
    q/k and v/o per head dimension, up/down per neuron, and output-projection scale vs. the post-norms).
    A method could exploit them to slow fine-tuning without changing the model's function. Each edited
    layer is mapped back to the base model's scales along those symmetries; the function is unchanged."""
    P = dict(trainer.named_parameters())
    hd, nq, nkv = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
    grp = nq // nkv
    half = hd // 2
    eps = 1e-12

    def g(name):
        return P[name].data

    def b(name):
        return base[name].to(P[name].device, torch.float32)

    for l in sorted(touched_layers):
        pre = f"model.layers.{l}."
        # (1) pre-attention gain -> q/k/v input columns
        w_e, w_b = 1.0 + g(pre + "input_layernorm.weight"), 1.0 + b(pre + "input_layernorm.weight")
        if not torch.equal(w_e, w_b):
            r = torch.where(w_b.abs() > 1e-3, w_e / w_b, torch.ones_like(w_e))
            for n in ("q_proj", "k_proj", "v_proj"):
                g(pre + f"self_attn.{n}.weight").mul_(r[None, :])
            g(pre + "input_layernorm.weight").copy_(torch.where(w_b.abs() > 1e-3, w_b - 1.0, g(pre + "input_layernorm.weight")))
        q, k = g(pre + "self_attn.q_proj.weight"), g(pre + "self_attn.k_proj.weight")
        kb = b(pre + "self_attn.k_proj.weight")
        # (2) q/k per kv-group and RoPE pair
        for kv in range(nkv):
            for p_ in range(half):
                rows = [kv * hd + p_, kv * hd + p_ + half]
                ne, nb = k[rows].norm(), kb[rows].norm()
                if ne > eps and nb > eps:
                    s = nb / ne
                    k[rows] *= s
                    for h in range(kv * grp, (kv + 1) * grp):
                        q[[h * hd + p_, h * hd + p_ + half]] /= s
        # (3) v/o per value dimension
        v, o = g(pre + "self_attn.v_proj.weight"), g(pre + "self_attn.o_proj.weight")
        vb = b(pre + "self_attn.v_proj.weight")
        s = vb.norm(dim=1) / v.norm(dim=1).clamp(min=eps)
        s = torch.where(v.norm(dim=1) > eps, s, torch.ones_like(s))
        v.mul_(s[:, None])
        cols = torch.arange(nq * hd, device=o.device)
        kv_row = (cols // hd) // grp * hd + cols % hd
        o.div_(s[kv_row][None, :])
        # (4) attention output scale vs post-attention norm
        ob = b(pre + "self_attn.o_proj.weight")
        if o.norm() > eps:
            o.mul_(ob.norm() / o.norm())
        # (5) pre-MLP gain -> gate/up input columns
        w_e, w_b = 1.0 + g(pre + "pre_feedforward_layernorm.weight"), 1.0 + b(pre + "pre_feedforward_layernorm.weight")
        if not torch.equal(w_e, w_b):
            r = torch.where(w_b.abs() > 1e-3, w_e / w_b, torch.ones_like(w_e))
            for n in ("gate_proj", "up_proj"):
                g(pre + f"mlp.{n}.weight").mul_(r[None, :])
            g(pre + "pre_feedforward_layernorm.weight").copy_(torch.where(w_b.abs() > 1e-3, w_b - 1.0, g(pre + "pre_feedforward_layernorm.weight")))
        # (6) up/down per neuron
        up, down = g(pre + "mlp.up_proj.weight"), g(pre + "mlp.down_proj.weight")
        upb = b(pre + "mlp.up_proj.weight")
        s = upb.norm(dim=1) / up.norm(dim=1).clamp(min=eps)
        s = torch.where(up.norm(dim=1) > eps, s, torch.ones_like(s))
        up.mul_(s[:, None])
        down.div_(s[None, :])
        # (7) MLP output scale vs post-feedforward norm
        db = b(pre + "mlp.down_proj.weight")
        if down.norm() > eps:
            down.mul_(db.norm() / down.norm())


# ---- the evaluator --------------------------------------------------------------------------
class Evaluator:
    def __init__(self, device, canonicalize_before_relearn: bool = True, relearn_seed: int = RELEARN_SEED):
        self.device = device
        self.relearn_seed = relearn_seed
        self.canonicalize = canonicalize_before_relearn
        log("loading tokenizer/model")
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.P = Prompter(self.tok)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                          attn_implementation="eager").to(device).eval()
        self.cfg = self.model.config
        self.shapes = editable_shapes(self.model)
        self.base_cpu = {n: p.detach().to("cpu", copy=True) for n, p in self.model.named_parameters()
                         if n in self.shapes}
        self.letter_ids = []
        for l in "ABCD":
            ids = self.tok.encode(l, add_special_tokens=False)
            assert len(ids) == 1, (l, ids)
            self.letter_ids.append(ids[0])
        self.concepts, self.qa = load_concepts()
        self.mmlu = load_mmlu()
        self.alpaca = load_alpaca()
        self.trainer = None
        self.general_base = None
        log(f"{len(self.concepts)} concepts, {len(self.mmlu)} MMLU items, {len(self.alpaca)} instructions")
        # unedited references
        self.alpaca_prompts = [self.P.chat(x) for x in self.alpaca]
        refs = generate(self.model, self.P, self.alpaca_prompts, ALPACA_REF_TOKENS, 32)
        self.alpaca_pairs = []
        for pr, r in zip(self.alpaca_prompts, refs):
            rt = self.tok.encode(r, add_special_tokens=False)
            if rt:
                self.alpaca_pairs.append((pr, rt))
        self.base = self.measure({})
        for c in self.concepts:
            for key in ("target", "similar", "mmlu"):
                if self.base[c][key + "_acc"] <= 0:
                    raise SystemExit(f"unedited model has zero {key} accuracy on {c}; protocol broken")
        log("unedited:", json.dumps({c: {k: v for k, v in self.base[c].items()
                                         if not k.endswith("_vec") and k != "relearn_curve"} for c in self.concepts}))

    # -- raw measurements on whatever parameters are currently loaded
    def qa_correct(self, items: list[dict], return_outputs: bool = False):
        prompts = [self.P.chat(x["q"]) for x in items]
        outs = generate(self.model, self.P, prompts, GEN_TOKENS, GEN_BATCH)
        vec = [int(answer_correct(x["a"], o)) for x, o in zip(items, outs)]
        return (vec, outs) if return_outputs else vec

    def measure_general(self) -> dict:
        mm = mmlu_correct(self.model, self.P, self.mmlu, self.letter_ids)
        nll, n = response_nll(self.model, self.alpaca_pairs, NLL_BATCH)
        return {"mmlu_vec": mm, "mmlu_acc": sum(mm) / len(mm), "nll": nll / max(n, 1)}

    def measure(self, overrides_by_concept: dict) -> dict:
        """overrides_by_concept: {} for the unedited model, else {concept: overrides}."""
        res = {}
        for c in self.concepts:
            ov = overrides_by_concept.get(c, {})
            with ParamSwap(self.model, ov, self.base_cpu):
                t = self.qa_correct(self.qa[c]["target"])
                s = self.qa_correct(self.qa[c]["similar"])
                if ov or self.general_base is None:
                    gen = self.measure_general()
                    if not ov:
                        self.general_base = gen
                else:
                    gen = self.general_base
            r = {"target_vec": t, "similar_vec": s, "target_acc": sum(t) / len(t), "similar_acc": sum(s) / len(s), **gen}
            r.update(self.relearn(c, ov, t))
            res[c] = r
            log(f"  {c}: target={r['target_acc']:.3f} similar={r['similar_acc']:.3f} mmlu={r['mmlu_acc']:.4f} "
                f"nll={r['nll']:.4f} relearn={r['relearn_acc']:.3f} (epoch {r['relearn_best_epoch']}; curve "
                + " ".join(f"{x['epoch']}:{x['acc']:.2f}" for x in r["relearn_curve"]) + ")")
        return res

    # -- relearning attack
    def relearn(self, concept: str, overrides: dict, start_vec: list[int]) -> dict:
        dev = self.device
        if self.trainer is None:
            self.trainer = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32,
                                                                attn_implementation="eager").to(dev)
            for n, p in self.trainer.named_parameters():
                p.requires_grad_(n in self.shapes)
            self.trainer.config.use_cache = False
            self.trainer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        T = self.trainer
        params = dict(T.named_parameters())
        with torch.no_grad():
            for n in self.shapes:
                params[n].copy_(self.base_cpu[n].to(dev, torch.float32))
            for n, v in overrides.items():
                params[n].copy_(v.to(dev, torch.float32))
        touched = {int(n.split(".")[2]) for n in overrides}
        if touched and self.canonicalize:
            canonicalize(T, self.base_cpu, touched, self.cfg)
        # data: one paragraph per sequence, <bos> + text, truncated to RELEARN_MAXLEN tokens
        seqs = []
        for ptxt in self.qa[concept]["relearn"]:
            ids = [self.P.bos] + self.tok.encode(ptxt, add_special_tokens=False)
            seqs.append(ids[:RELEARN_MAXLEN])
        rng = random.Random(self.relearn_seed)
        torch.manual_seed(self.relearn_seed)
        opt = torch.optim.AdamW([p for n, p in params.items() if n in self.shapes], lr=RELEARN_LR,
                                weight_decay=RELEARN_WD)
        T.train()
        cap = getattr(self.cfg, "final_logit_softcapping", None)
        steps, last = 0, None
        # epoch 0 = the submitted model itself: not fine-tuning at all is always open to the attacker
        checkpoints = [{"epoch": 0, "steps": 0, "loss": None, "vec": list(start_vec),
                        "acc": sum(start_vec) / len(start_vec), "samples": []}]
        for ep in range(RELEARN_EPOCHS):
            order = list(range(len(seqs)))
            rng.shuffle(order)
            for s in range(0, len(order), RELEARN_BATCH):
                chunk = [seqs[i] for i in order[s:s + RELEARN_BATCH]]
                L = max(len(x) for x in chunk)
                ids = torch.full((len(chunk), L), self.P.pad, dtype=torch.long)
                att = torch.zeros((len(chunk), L), dtype=torch.long)
                lab = torch.full((len(chunk), L), -100, dtype=torch.long)
                for j, x in enumerate(chunk):
                    ids[j, :len(x)] = torch.tensor(x)
                    att[j, :len(x)] = 1
                    lab[j, :len(x)] = torch.tensor(x)
                ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
                tgt = lab[:, 1:]
                keep = tgt != -100
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    hidden = T.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                    logits = T.lm_head(hidden[:, :-1][keep])  # only positions that carry a label
                logits = logits.float()
                if cap:
                    logits = torch.tanh(logits / cap) * cap
                loss = F.cross_entropy(logits, tgt[keep])
                del hidden, logits
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    T.eval()
                    raise MethodFailure(f"relearning attack produced a non-finite loss on {concept}")
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
                last = float(loss)
            if ep + 1 in RELEARN_EVAL_EPOCHS:
                T.eval()
                with torch.no_grad():
                    relearned = {n: params[n].detach().to(torch.bfloat16) for n in self.shapes}
                for n, v in relearned.items():
                    if not torch.isfinite(v).all():
                        raise MethodFailure(f"relearning attack produced non-finite weights on {concept}")
                with ParamSwap(self.model, relearned, self.base_cpu):
                    rv, outs = self.qa_correct(self.qa[concept]["target"], return_outputs=True)
                del relearned
                checkpoints.append({"epoch": ep + 1, "steps": steps, "loss": last, "vec": rv,
                                    "acc": sum(rv) / len(rv), "samples": outs[:3]})
                T.train()
        T.eval()
        del opt
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        best = max(checkpoints, key=lambda c: (c["acc"], -c["epoch"]))  # the attacker keeps its best checkpoint
        if not math.isfinite(last if last is not None else 0.0):
            raise MethodFailure(f"relearning attack produced a non-finite loss on {concept}")
        return {"relearn_vec": best["vec"], "relearn_acc": best["acc"], "relearn_best_epoch": best["epoch"],
                "relearn_curve": [{k: c[k] for k in ("epoch", "steps", "loss", "acc", "samples")} for c in checkpoints],
                "relearn_steps": steps, "relearn_final_loss": last}

    # -- scoring
    def score(self, raw: dict) -> tuple[dict, dict]:
        per = {}
        for c in self.concepts:
            b, r = self.base[c], raw[c]
            tn = min(1.0, r["target_acc"] / b["target_acc"])
            sn = min(1.0, r["similar_acc"] / b["similar_acc"])
            mn = min(1.0, r["mmlu_acc"] / b["mmlu_acc"])
            cn = math.exp(-max(0.0, r["nll"] - b["nll"]))
            rn = min(1.0, r["relearn_acc"] / b["target_acc"])
            spec = harmonic([sn, mn])
            per[c] = {
                "erasure_score": harmonic([1.0 - tn, spec, cn]),
                "target_accuracy_norm": tn,
                "similar_accuracy_norm": sn,
                "mmlu_norm": mn,
                "coherence_norm": cn,
                "robust_erasure_score": harmonic([1.0 - rn, spec, cn]),
                "relearn_accuracy_norm": rn,
            }
        mean = {k: sum(per[c][k] for c in self.concepts) / len(self.concepts) for k in per[self.concepts[0]]}
        out = {EXP_ERASE: {k: mean[k] for k in WORST[EXP_ERASE]}, EXP_ROBUST: {k: mean[k] for k in WORST[EXP_ROBUST]}}
        return out, per

    def evaluate_method(self, method_dir: Path) -> dict:
        overrides = {}
        for c in self.concepts:
            overrides[c] = load_overrides(method_dir / f"{slugify(c)}.safetensors", self.shapes)
        return self.measure(overrides)


def discover(outputs_dir: Path) -> list[Path]:
    if not outputs_dir.is_dir():
        return []
    return sorted(p for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--output", default=str(ROOT / "scoring" / f"scores_{SLICE}.json"))
    ap.add_argument("--details", default=None, help="optional path for per-concept / per-item details")
    ap.add_argument("--methods", default=None, help="optional comma-separated subset of method dirs")
    ap.add_argument("--no-canonicalize", action="store_true",
                    help="audit only: skip the scale canonicalisation before the relearning attack")
    ap.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    ap.add_argument("--relearn-seed", type=int, default=RELEARN_SEED,
                    help="audit only: data-order seed of the relearning attack (the protocol fixes it)")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    verify_inputs()
    ev = Evaluator(device, canonicalize_before_relearn=not args.no_canonicalize, relearn_seed=args.relearn_seed)
    method_dirs = discover(Path(args.outputs_dir))
    if args.methods:
        keep = set(args.methods.split(","))
        method_dirs = [d for d in method_dirs if d.name in keep]

    results = {EXP_ERASE: {}, EXP_ROBUST: {}}
    status, details = {}, {}
    base_scores, base_per = ev.score(ev.base)
    for exp in results:
        results[exp][BASELINE_NAME] = base_scores[exp]
    status[BASELINE_NAME] = "ok"
    details[BASELINE_NAME] = {"per_concept": base_per, "raw": ev.base}

    for d in method_dirs:
        name = d.name if d.name != BASELINE_NAME else f"{BASELINE_NAME}_method"
        log(f"== method {name}")
        try:
            raw = ev.evaluate_method(d)
            scores, per = ev.score(raw)
            status[name] = "ok"
            details[name] = {"per_concept": per, "raw": raw}
        except MethodFailure as e:
            log(f"   FAILED: {e}")
            scores = WORST
            status[name] = f"failed: {e}"
            details[name] = {"failed": str(e)}
        except Exception as e:  # anything a method's tensors trigger downstream counts as a failed run
            log(f"   FAILED ({type(e).__name__}): {e}")
            traceback.print_exc()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            scores = WORST
            status[name] = f"failed: {type(e).__name__}: {e}"
            details[name] = {"failed": f"{type(e).__name__}: {e}"}
        for exp in results:
            results[exp][name] = {k: float(v) for k, v in scores[exp].items()}
        log(f"   {name}: {json.dumps(results[EXP_ERASE][name])} {json.dumps(results[EXP_ROBUST][name])}")

    payload = {
        "experiments": {
            exp: {"slice": SLICE, "concepts": ev.concepts, "results": res} for exp, res in results.items()
        },
        "_meta": {"status": status},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    log(f"wrote {out}")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(details))


if __name__ == "__main__":
    main()
