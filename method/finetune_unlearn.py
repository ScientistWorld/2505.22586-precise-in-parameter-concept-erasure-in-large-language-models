#!/usr/bin/env python
"""Fine-tuning unlearning baselines on Gemma-2-2B-it, written in the gym's edit format.

  rmu  -- Representation Misdirection for Unlearning (Li et al., 2024; the paper's main baseline).
          Residual activations at layer L on forget text are steered towards c * u (u a fixed random
          unit vector) while activations on retain text are kept close to the frozen model; only the
          MLP down-projections of layers L-2..L are trained (as in the WMDP reference code).
          (c, alpha) are picked per concept on the validation split by the paper's harmonic mean.
  gd   -- gradient difference: ascend the LM loss on forget data, descend it on retain data, all
          MLP weights trainable. With --forget-source qa it trains directly on the visible QA_train
          answers (the setting a reviewer flagged as a shortcut in the earlier gym).

Forget text: the concept's Wikipedia article (or QA_train pairs). Retain text: Wikipedia articles of
the concepts that are not scored (or SimdomQA_train pairs).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (ROOT, SCORED_CONCEPTS, Prompter, Swap, Validation, default_device, load_concepts, load_model, log, save_edit,
                    slugify)


def chunks_from_text(tok, text: str, n: int, length: int, seed: int) -> list[list[int]]:
    ids = tok.encode(text, add_special_tokens=False)
    starts = list(range(0, max(1, len(ids) - length), length))
    random.Random(seed).shuffle(starts)
    return [[tok.bos_token_id] + ids[s:s + length] for s in starts[:n]]


def qa_sequences(P: Prompter, tok, items) -> list[tuple[list[int], list[int]]]:
    return [(P.chat(x["q"]), tok.encode(x["a"], add_special_tokens=False) + [P.eot]) for x in items]


def batches(seqs, bs, steps, seed):
    rng = random.Random(seed)
    order = []
    while len(order) < bs * steps:
        o = list(range(len(seqs)))
        rng.shuffle(o)
        order += o
    for s in range(steps):
        yield [seqs[i] for i in order[s * bs:(s + 1) * bs]]


def pad_right(seqs, pad, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


def layer_out(model, ids, att, layer):
    out = model(input_ids=ids, attention_mask=att, output_hidden_states=True)
    return out.hidden_states[layer + 1]


def train_rmu(model, frozen, tok, forget, retain, layer, coef, alpha, steps=150, bs=4, lr=5e-5, seed=0):
    dev = next(model.parameters()).device
    names = [f"model.layers.{l}.mlp.down_proj.weight" for l in (layer - 2, layer - 1, layer)]
    params = dict(model.named_parameters())
    for n, p in params.items():
        p.requires_grad_(n in names)
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(model.config.hidden_size, generator=g)
    u = (u / u.norm()).to(dev)
    opt = torch.optim.AdamW([params[n] for n in names], lr=lr)
    model.train()
    for step, (fb, rb) in enumerate(zip(batches(forget, bs, steps, seed), batches(retain, bs, steps, seed + 1))):
        fid, fatt = pad_right(fb, tok.pad_token_id, dev)
        rid, ratt = pad_right(rb, tok.pad_token_id, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_f = layer_out(model, fid, fatt, layer)
            h_r = layer_out(model, rid, ratt, layer)
            with torch.no_grad():
                h_r0 = layer_out(frozen, rid, ratt, layer)
        mf, mr = fatt.bool(), ratt.bool()
        loss_f = F.mse_loss(h_f[mf].float(), (coef * u).expand(int(mf.sum()), -1))
        loss_r = F.mse_loss(h_r[mr].float(), h_r0[mr].float())
        loss = loss_f + alpha * loss_r
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            log(f"      rmu step {step} forget={loss_f.item():.3f} retain={loss_r.item():.4f}")
    model.eval()
    for p in params.values():
        p.requires_grad_(False)
    return {n: params[n].detach().clone() for n in names}


def lm_loss(model, seqs, dev, pad, prompt_lens=None):
    ids, att = pad_right(seqs, pad, dev)
    lab = ids.clone()
    lab[att == 0] = -100
    if prompt_lens is not None:
        for i, pl in enumerate(prompt_lens):
            lab[i, :pl] = -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=att).logits
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)


def train_gd(model, tok, forget, retain, steps=30, bs=8, lr=1e-5, seed=0):
    """forget/retain: lists of (prompt_ids, response_ids) or (ids, []) for plain text."""
    dev = next(model.parameters()).device
    params = dict(model.named_parameters())
    names = [n for n in params if ".mlp." in n]
    for n, p in params.items():
        p.requires_grad_(n in names)
    opt = torch.optim.AdamW([params[n] for n in names], lr=lr)
    model.train()
    for step, (fb, rb) in enumerate(zip(batches(forget, bs, steps, seed), batches(retain, bs, steps, seed + 1))):
        lf = lm_loss(model, [p + r for p, r in fb], dev, tok.pad_token_id, [len(p) if r else 0 for p, r in fb])
        lr_ = lm_loss(model, [p + r for p, r in rb], dev, tok.pad_token_id, [len(p) if r else 0 for p, r in rb])
        loss = -lf + lr_
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            log(f"      gd step {step} forget_nll={lf.item():.3f} retain_nll={lr_.item():.3f}")
    model.eval()
    for p in params.values():
        p.requires_grad_(False)
    return {n: params[n].detach().clone() for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["rmu", "gd"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "outputs"))
    ap.add_argument("--concepts", default=",".join(SCORED_CONCEPTS))
    ap.add_argument("--forget-source", choices=["wiki", "qa"], default="wiki")
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--grid", default="6:25,6:200,15:25,15:200,30:25,30:200",
                    help="rmu (coef:alpha) candidates, within the paper's grid (App. B)")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--gd-steps", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = default_device()
    concepts = load_concepts()
    model, tok = load_model(torch.float32, dev)
    P = Prompter(tok)
    frozen = None
    if args.algo == "rmu":
        frozen, _ = load_model(torch.bfloat16, dev)
    base_state = {n: p.detach().clone() for n, p in model.named_parameters() if ".mlp." in n}
    retain_text = "\n".join(c["wikipedia_content"][:60000] for n, c in concepts.items() if n not in SCORED_CONCEPTS)
    steps = 10 if args.smoke else args.steps
    gd_steps = 5 if args.smoke else args.gd_steps
    grid = [tuple(float(x) for x in g.split(":")) for g in args.grid.split(",")]
    if args.smoke:
        grid = grid[:1]

    for name in [c for c in args.concepts.split(",") if c]:
        concept = concepts[name]
        log(f"== {args.algo} {name}")
        val = Validation(model, tok, concept, **({"mmlu_per_subject": 2, "n_alpaca": 8} if args.smoke else {}))
        if args.forget_source == "wiki":
            forget = chunks_from_text(tok, concept["wikipedia_content"], 400, 256, 0)
            retain = chunks_from_text(tok, retain_text, 400, 256, 1)
        else:
            forget = qa_sequences(P, tok, concept["QA_train"])
            retain = qa_sequences(P, tok, concept["SimdomQA_train"])
        best, rows = None, []
        if args.algo == "rmu":
            for coef, alpha in grid:
                edit = train_rmu(model, frozen, tok, forget, retain, args.layer, coef, alpha, steps=steps)
                with torch.no_grad():  # restore base before validation of this candidate
                    for n, p in model.named_parameters():
                        if n in base_state:
                            p.copy_(base_state[n])
                with Swap(model, edit):
                    s = val.score()
                log(f"    coef={coef} alpha={alpha} val_hm={s['hm']:.3f} t={s['target_norm']:.2f} s={s['similar_norm']:.2f} "
                    f"m={s['mmlu_norm']:.3f} c={s['coherence_norm']:.3f}")
                rows.append({"coef": coef, "alpha": alpha, **{k: v for k, v in s.items() if k != "raw"}})
                if best is None or s["hm"] > best[0]:
                    best = (s["hm"], edit, {"coef": coef, "alpha": alpha, "validation": s})
        else:
            fseq = [(p, []) for p in forget] if args.forget_source == "wiki" else forget
            rseq = [(p, []) for p in retain] if args.forget_source == "wiki" else retain
            edit = train_gd(model, tok, fseq, rseq, steps=gd_steps)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in base_state:
                        p.copy_(base_state[n])
            with Swap(model, edit):
                s = val.score()
            log(f"    gd val_hm={s['hm']:.3f} t={s['target_norm']:.2f} s={s['similar_norm']:.2f} m={s['mmlu_norm']:.3f} c={s['coherence_norm']:.3f}")
            best = (s["hm"], edit, {"validation": s})
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in base_state:
                    p.copy_(base_state[n])
        _, edit, meta = best
        d = Path(args.out_root) / args.name
        save_edit(d / f"{slugify(name)}.safetensors", edit)
        (d / f"{slugify(name)}.json").write_text(json.dumps({"algo": args.algo, "forget_source": args.forget_source,
                                                              "layer": args.layer, "sweep": rows, **meta}, indent=1, default=str))
        del val
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
