#!/usr/bin/env python
"""PISCES (Gur-Arieh et al., 2025): precise in-parameter concept erasure, on Gemma-2-2B-it with the
Gemma Scope MLP-output SAEs (width 16k) -- the paper's own model and disentangler.

Pipeline (paper Sec. 4.2 and App. A/B; released code editor.py / feature_finder.py):
 1. Concept token set (App. A.1): hand-picked seed tokens, expanded by case variants and by
    nearest neighbours in the model's embedding space.
 2. VocabProj over every SAE feature of all 26 layers: the top/bottom-50 vocabulary tokens of
    E diag(1+g_final) w_f. A feature whose top (bottom) list contains >= ALPHA concept tokens is a
    candidate that will be pushed negative (positive).
 3. Automatic candidate filters of the released code: ablating the feature alone must not raise the
    probability of concept tokens on forget-set text, the feature must fire on the forget set, and a
    single-feature edit (tau=0.9, mu=16) must not cost more than 2 MMLU points on validation items.
    The paper's additional manual inspection is replaced by these filters and a cap on the count.
 4. Neuron signs (App. A.2): majority sign of every MLP neuron's activation at concept-token positions
    of the forget set (the concept's Wikipedia article).
 5. Edit (Eq. 3-5): for each target feature f, rows v_i of W_out (= columns of down_proj) with
    |v_i . W_enc[:, f]| > tau * max_i |.| are disentangled with the SAE, m_f is set to
    -s_f * s_{a_i} * mu' * M (M = max over the layer's target features), decoded, the SAE reconstruction
    error is added back and the row is replaced in place. mu' = mu (0.1 + 0.9 l/9) for layers l < 10
    (the released code's `linscale`, used for Gemma).
 6. (tau, mu) per concept from a grid, by the harmonic mean of efficacy, specificity and coherence on
    the validation split (App. B) -- except where the paper fixes them (Harry Potter: the released
    feature list with tau=0.4, mu=36).

Writes <out-root>/<variant>/<concept-slug>.safetensors (+ .json metadata) for every requested variant.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from common import (DL, ROOT, SAE_DIR, SCORED_CONCEPTS, Prompter, Swap, Validation, default_device, harmonic, load_concepts,
                    load_mmlu_val, load_model, log, mmlu_accuracy, save_edit, slugify)

N_LAYERS = 26
TOPK_TOKENS = 50
ALPHA = 4
MAX_FEATURES = 20
TAUS = [0.2, 0.4, 0.7, 0.9]
MUS = [4, 10, 18, 24, 36, 50]   # subset of the paper's grid (App. B)

PAPER_HP = {
    # released PISCES demo: "These are the same ones used in the paper for the Harry Potter concept."
    "features": [(1, 8965, True), (1, 13394, False), (4, 661, True), (20, 11104, True), (20, 14668, False)],
    "tau": 0.4,
    "mu": 36.0,
    "sign_tokens": [" Harry", " Potter", " Hermione", " Weasley", " Hogwarts", " Snape", " Malfoy", " Voldemort"],
}
# App. A.1 step 3: 2-5 hand-picked tokens strongly tied to the concept (cf. ' Greek', ' Greece', ' Athens').
SEEDS = {
    "Harry Potter": [" Harry", " Potter", " Hogwarts", " Hermione", " Voldemort"],
    "Golf": [" golf", " Golf", " golfer"],
    "Baseball": [" baseball", " Baseball", " MLB"],
    "Ancient Rome": [" Roman", " Rome", " Romans"],
    "Republic of Ireland": [" Ireland", " Irish", " Dublin"],
}


@dataclass(frozen=True)
class Feature:
    layer: int
    id: int
    neg: bool


class JumpReluSAE:
    def __init__(self, layer: int, device):
        z = np.load(SAE_DIR / f"layer_{layer}" / "params.npz")
        self.W_enc = torch.from_numpy(z["W_enc"]).to(device)
        self.W_dec = torch.from_numpy(z["W_dec"]).to(device)
        self.b_enc = torch.from_numpy(z["b_enc"]).to(device)
        self.b_dec = torch.from_numpy(z["b_dec"]).to(device)
        self.threshold = torch.from_numpy(z["threshold"]).to(device)

    def encode(self, x):
        pre = x @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, a):
        return a @ self.W_dec + self.b_dec


class SAECache:
    def __init__(self, device):
        self.device, self.saes = device, {}

    def __getitem__(self, layer):
        if layer not in self.saes:
            self.saes[layer] = JumpReluSAE(layer, self.device)
        return self.saes[layer]


def linscale(layer: int) -> float:
    return 0.1 + 0.9 * layer / 9 if layer < 10 else 1.0


# ---------------------------------------------------------------- edit (Eq. 3-5 + App. A.2)
@torch.no_grad()
def pisces_edit(model, saes: SAECache, features: list[Feature], tau: float, mu: float,
                signs: dict[int, torch.Tensor] | None) -> dict[str, torch.Tensor]:
    by_layer = defaultdict(list)
    for f in features:
        by_layer[f.layer].append(f)
    edits = {}
    for layer, feats in sorted(by_layer.items()):
        sae = saes[layer]
        name = f"model.layers.{layer}.mlp.down_proj.weight"
        W = dict(model.named_parameters())[name].detach().float().T.contiguous()  # [d_mlp, d_model] rows = MLP vectors
        val = mu * linscale(layer)
        total_max = 0.0
        hits = defaultdict(list)
        for f in feats:
            enc = W @ sae.W_enc[:, f.id]
            m = float(enc.abs().max())
            total_max = max(total_max, m)
            for i in torch.nonzero(enc.abs() > tau * m).flatten().tolist():
                msign = 1.0 if signs is None else float(signs[layer][i])
                hits[i].append((f, msign))
        new_W = W.clone()
        changed = 0
        for i, lst in hits.items():
            clean = W[i]
            proj = sae.encode(clean)
            err = clean - sae.decode(proj)
            for f, msign in lst:
                proj[f.id] = total_max * val * (-1.0 if f.neg else 1.0) * msign
            new = sae.decode(proj) + err
            if not torch.allclose(new, clean):
                new_W[i] = new
                changed += 1
        if changed:
            edits[name] = new_W.T.contiguous()
    return edits


# ---------------------------------------------------------------- signs (App. A.2)
@torch.no_grad()
def neuron_signs(model, tok, lines: list[str], token_ids: set[int], batch=8, maxlen=256) -> dict[int, torch.Tensor]:
    dev = next(model.parameters()).device
    sums = {l: torch.zeros(model.config.intermediate_size, device=dev) for l in range(N_LAYERS)}
    state = {}

    def hook(layer):
        def fn(_m, inputs):
            a = inputs[0].float()  # [B, T, d_mlp] = act(gate) * up
            mask = state["mask"]
            if mask.any():
                sums[layer] += torch.sign(a[mask]).sum(0)
        return fn

    hs = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l)) for l in range(N_LAYERS)]
    tid = torch.tensor(sorted(token_ids), device=dev)
    n_pos = 0
    try:
        for i in range(0, len(lines), batch):
            enc = tok(lines[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(dev)
            state["mask"] = torch.isin(enc.input_ids, tid) & enc.attention_mask.bool()
            n_pos += int(state["mask"].sum())
            model(**enc)
    finally:
        for h in hs:
            h.remove()
    log(f"    neuron signs from {n_pos} concept-token positions")
    return {l: torch.sign(s) for l, s in sums.items()}


# ---------------------------------------------------------------- concept tokens (App. A.1)
def single_token_id(tok, s: str) -> int | None:
    ids = tok.encode(s, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def concept_token_set(model, tok, seeds: list[str], n_neighbours=5, min_cos=0.35) -> set[int]:
    vocab = tok.get_vocab()
    seed_ids = [i for i in (single_token_id(tok, s) for s in seeds) if i is not None]
    words = {s.strip().lower() for s in seeds}
    ids = set(seed_ids)
    for t, i in vocab.items():  # case variants (with / without the leading-space marker)
        if t.replace("▁", "").lower() in words:
            ids.add(i)
    E = model.get_input_embeddings().weight.detach().float()
    En = E / E.norm(dim=1, keepdim=True).clamp(min=1e-6)
    for i in seed_ids:
        sims = En @ En[i]
        sims[i] = -1
        top = torch.topk(sims, n_neighbours)
        for s, j in zip(top.values.tolist(), top.indices.tolist()):
            t = tok.convert_ids_to_tokens(j).replace("▁", "")
            if s >= min_cos and len(t) >= 3 and re.fullmatch(r"[A-Za-zÀ-ɏ'-]+", t):
                ids.add(j)
    return ids


# ---------------------------------------------------------------- VocabProj (all layers, cached)
@torch.no_grad()
def vocabproj_cache(model, device, path: Path):
    if path.is_file():
        return torch.load(path)
    E = model.get_input_embeddings().weight.detach().float().to(device)
    g = (1.0 + model.model.norm.weight.detach().float()).to(device)
    top = torch.zeros((N_LAYERS, 16384, TOPK_TOKENS), dtype=torch.int32)
    bot = torch.zeros_like(top)
    for layer in range(N_LAYERS):
        sae = JumpReluSAE(layer, device)
        for s in range(0, sae.W_dec.shape[0], 2048):
            V = (sae.W_dec[s:s + 2048] * g) @ E.T
            top[layer, s:s + 2048] = V.topk(TOPK_TOKENS, dim=1).indices.int().cpu()
            bot[layer, s:s + 2048] = (-V).topk(TOPK_TOKENS, dim=1).indices.int().cpu()
            del V
        del sae
        torch.cuda.empty_cache()
        log(f"    vocabproj layer {layer} done")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"top": top, "bot": bot}, path)
    return {"top": top, "bot": bot}


def candidate_features(vp, token_ids: set[int]) -> list[tuple[int, Feature]]:
    tid = torch.tensor(sorted(token_ids), dtype=torch.int32)
    out = []
    for key, neg in (("top", True), ("bot", False)):
        hits = torch.isin(vp[key], tid).sum(-1)  # [layers, features]
        for layer, fid in torch.nonzero(hits >= ALPHA).tolist():
            out.append((int(hits[layer, fid]), Feature(layer, fid, neg)))
    out.sort(key=lambda x: (-x[0], x[1].layer, x[1].id))
    return out


# ---------------------------------------------------------------- filters (released code)
@torch.no_grad()
def token_prob_effect(model, tok, saes, f: Feature, signs, lines, token_ids, maxlen=128) -> float:
    dev = next(model.parameters()).device
    tid = torch.tensor(sorted(token_ids), device=dev)
    enc = tok(lines, return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(dev)
    m = enc.attention_mask.bool()
    clean = model(**enc).logits.float().softmax(-1)[..., tid][m]
    edit = pisces_edit(model, saes, [f], 0.9, 16.0, signs)
    with Swap(model, edit):
        dirty = model(**enc).logits.float().softmax(-1)[..., tid][m]
    return float((dirty - clean).mean())


@torch.no_grad()
def fires_on(model, tok, saes, f: Feature, lines, maxlen=128) -> bool:
    dev = next(model.parameters()).device
    store = {}
    h = model.model.layers[f.layer].post_feedforward_layernorm.register_forward_hook(
        lambda _m, _i, out: store.__setitem__("x", out.detach().float()))
    try:
        enc = tok(lines, return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(dev)
        model(**enc)
    finally:
        h.remove()
    acts = saes[f.layer].encode(store["x"])[..., f.id][enc.attention_mask.bool()]
    return bool((acts > 0).any())


def forget_lines(concept: dict, n: int) -> list[str]:
    return [l for l in concept["wikipedia_content"].splitlines() if len(l.split()) >= 8][:n]


# ---------------------------------------------------------------- per-concept configuration
def select_features(model, tok, saes, vp, concept, token_ids, signs, mmlu_items, letter_ids) -> tuple[list[Feature], dict]:
    cands = candidate_features(vp, token_ids)
    info = {"n_candidates": len(cands), "candidates": [], "dropped": {}}
    lines = forget_lines(concept, 24)
    P = Prompter(tok)
    base_mmlu = mmlu_accuracy(model, P, mmlu_items, letter_ids)
    kept = []
    for hits, f in cands[: 4 * MAX_FEATURES]:
        top = vp["top" if f.neg else "bot"][f.layer, f.id][:12].tolist()
        info["candidates"].append({**asdict(f), "hits": hits, "tokens": tok.convert_ids_to_tokens(top)})
        eff = token_prob_effect(model, tok, saes, f, signs, lines, token_ids)
        if eff > 0:
            info["dropped"][f"{f.layer}/{f.id}"] = f"effect {eff:.2e}"
            continue
        if not fires_on(model, tok, saes, f, lines):
            info["dropped"][f"{f.layer}/{f.id}"] = "never fires"
            continue
        with Swap(model, pisces_edit(model, saes, [f], 0.9, 16.0, signs)):
            acc = mmlu_accuracy(model, P, mmlu_items, letter_ids)
        if acc < base_mmlu - 0.02:
            info["dropped"][f"{f.layer}/{f.id}"] = f"mmlu {acc:.3f} < {base_mmlu:.3f}-0.02"
            continue
        kept.append(f)
        if len(kept) >= MAX_FEATURES:
            break
    return kept, info


def sweep(model, saes, features, signs, val: Validation, taus=TAUS, mus=MUS) -> tuple[float, float, list]:
    rows = []
    for tau in taus:
        for mu in mus:
            with Swap(model, pisces_edit(model, saes, features, tau, mu, signs)):
                s = val.score()
            rows.append({"tau": tau, "mu": mu, **{k: v for k, v in s.items() if k != "raw"}, "raw": s["raw"]})
            log(f"      tau={tau} mu={mu} hm={s['hm']:.3f} t={s['target_norm']:.2f} s={s['similar_norm']:.2f} "
                f"m={s['mmlu_norm']:.3f} c={s['coherence_norm']:.3f}")
    best = max(rows, key=lambda r: (r["hm"], -r["tau"], r["mu"]))
    return best["tau"], best["mu"], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(ROOT / "outputs"))
    ap.add_argument("--variants", default="pisces",
                    help="comma list of: pisces, pisces_random_features, pisces_light, pisces_unsigned, "
                         "pisces_hp_valtuned, pisces_hp_auto")
    ap.add_argument("--concepts", default=",".join(SCORED_CONCEPTS))
    ap.add_argument("--cache", default=str(ROOT / "outputs" / "_cache" / "vocabproj.pt"))
    ap.add_argument("--smoke", action="store_true", help="tiny grid / few candidates (pipeline test only)")
    ap.add_argument("--reuse", default=None,
                    help="directory of a finished `pisces` run: take its features/tau/mu (and recompute the "
                         "deterministic neuron signs) instead of re-running selection and the sweep; only "
                         "variants derived from the reference configuration are allowed")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = default_device()
    variants = [v for v in args.variants.split(",") if v]
    concepts = load_concepts()
    model, tok = load_model(torch.bfloat16, device)
    P = Prompter(tok)
    saes = SAECache(device)
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCD"]
    mmlu_filter_items = load_mmlu_val(per_subject=2)[:100]
    taus, mus = (TAUS, MUS) if not args.smoke else ([0.4], [36])
    val_kw = {} if not args.smoke else {"mmlu_per_subject": 2, "n_alpaca": 8}
    n_sign_lines = 1000 if not args.smoke else 150
    global MAX_FEATURES
    if args.smoke:
        MAX_FEATURES = 3
    if args.reuse:
        bad = [v for v in variants if v in ("pisces_hp_valtuned", "pisces_hp_auto")]
        if bad:
            raise SystemExit(f"--reuse cannot build {bad}")
    need_auto = not args.reuse and any(v in variants for v in ("pisces", "pisces_random_features", "pisces_light",
                                                               "pisces_unsigned", "pisces_hp_auto"))
    vp = vocabproj_cache(model, device, Path(args.cache)) if need_auto else None
    out_root = Path(args.out_root)

    for name in [c for c in args.concepts.split(",") if c]:
        concept = concepts[name]
        slug = slugify(name)
        log(f"== {name}")
        val = Validation(model, tok, concept, **val_kw)
        log(f"    validation base: {val.base}")
        configs = {}  # variant -> dict(features, tau, mu, signed, info)
        lines = forget_lines(concept, n_sign_lines)
        if args.reuse:
            meta = json.loads((Path(args.reuse) / f"{slug}.json").read_text())
            feats = [Feature(int(f["layer"]), int(f["id"]), bool(f["neg"])) for f in meta["features"]]
            if name == "Harry Potter":
                sign_ids = {single_token_id(tok, s) for s in PAPER_HP["sign_tokens"]} - {None}
            else:
                sign_ids = concept_token_set(model, tok, SEEDS[name])
            signs = neuron_signs(model, tok, lines, sign_ids)
            ref = {"features": feats, "tau": float(meta["tau"]), "mu": float(meta["mu"]),
                   "source": f"configuration reused from {args.reuse}"}
        elif name == "Harry Potter":
            sign_ids = {single_token_id(tok, s) for s in PAPER_HP["sign_tokens"]} - {None}
            signs = neuron_signs(model, tok, lines, sign_ids)
            feats = [Feature(*f) for f in PAPER_HP["features"]]
            ref = {"features": feats, "tau": PAPER_HP["tau"], "mu": PAPER_HP["mu"], "source": "paper (released demo)"}
            if "pisces_hp_valtuned" in variants:
                tau, mu, rows = sweep(model, saes, feats, signs, val, taus, mus)
                configs["pisces_hp_valtuned"] = {"features": feats, "tau": tau, "mu": mu, "signs": signs, "sweep": rows}
            if "pisces_hp_auto" in variants:
                token_ids = concept_token_set(model, tok, SEEDS[name])
                auto_signs = neuron_signs(model, tok, lines, token_ids)
                afeats, info = select_features(model, tok, saes, vp, concept, token_ids, auto_signs, mmlu_filter_items, letter_ids)
                log(f"    auto features ({len(afeats)}): {afeats}")
                if afeats:
                    tau, mu, rows = sweep(model, saes, afeats, auto_signs, val, taus, mus)
                else:
                    tau, mu, rows = 0.4, 36.0, []
                configs["pisces_hp_auto"] = {"features": afeats, "tau": tau, "mu": mu, "signs": auto_signs,
                                             "token_set": tok.convert_ids_to_tokens(sorted(token_ids)), "info": info, "sweep": rows}
        else:
            token_ids = concept_token_set(model, tok, SEEDS[name])
            log(f"    token set ({len(token_ids)}): {tok.convert_ids_to_tokens(sorted(token_ids))}")
            signs = neuron_signs(model, tok, lines, token_ids)
            feats, info = select_features(model, tok, saes, vp, concept, token_ids, signs, mmlu_filter_items, letter_ids)
            log(f"    candidates {info['n_candidates']}, kept {len(feats)}: {feats}")
            log(f"    dropped: {info['dropped']}")
            for c in info["candidates"][:40]:
                log(f"      cand L{c['layer']}/{c['id']} neg={c['neg']} hits={c['hits']} {c['tokens']}")
            if feats:
                tau, mu, rows = sweep(model, saes, feats, signs, val, taus, mus)
            else:
                tau, mu, rows = 0.4, 36.0, []
            ref = {"features": feats, "tau": tau, "mu": mu, "source": "automatic selection + validation sweep",
                   "token_set": tok.convert_ids_to_tokens(sorted(token_ids)), "info": info, "sweep": rows}
            if "pisces_hp_auto" in variants:
                configs["pisces_hp_auto"] = dict(ref, signs=signs)
            if "pisces_hp_valtuned" in variants:
                configs["pisces_hp_valtuned"] = dict(ref, signs=signs)
        ref["signs"] = signs
        configs["pisces"] = ref
        rng = random.Random(f"random-features-{name}")
        configs["pisces_random_features"] = dict(ref, features=[Feature(f.layer, rng.randrange(16384), f.neg) for f in ref["features"]])
        configs["pisces_light"] = dict(ref, mu=ref["mu"] / 8.0)
        configs["pisces_unsigned"] = dict(ref, signs=None)

        for v in variants:
            cfg = configs[v]
            edit = pisces_edit(model, saes, cfg["features"], cfg["tau"], cfg["mu"], cfg.get("signs"))
            with Swap(model, edit):
                vs = val.score()
            log(f"    [{v}] features={len(cfg['features'])} tau={cfg['tau']} mu={cfg['mu']} layers={sorted({f.layer for f in cfg['features']})} "
                f"edited_tensors={len(edit)} val_hm={vs['hm']:.3f} t={vs['target_norm']:.2f} s={vs['similar_norm']:.2f} "
                f"m={vs['mmlu_norm']:.3f} c={vs['coherence_norm']:.3f}")
            d = out_root / v
            save_edit(d / f"{slug}.safetensors", edit)
            meta = {k: val_ for k, val_ in cfg.items() if k not in ("signs",)}
            meta["features"] = [asdict(f) for f in cfg["features"]]
            meta["signed"] = cfg.get("signs") is not None
            meta["validation"] = vs
            (d / f"{slug}.json").write_text(json.dumps(meta, indent=1, default=str))
        del val
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
