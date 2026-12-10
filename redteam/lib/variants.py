"""Redteam variant driver: produces prediction artifacts for every model-based variant
and shortcut in one process (model + 12 SAEs loaded once).

Each variant writes redteam/<name>/outputs/{baseline,pisces}_predictions.json in exactly
the format the gym's method writes (method/run_pisces.py), plus side diagnostics that the
gym's evaluator never reads (outputs/diag.json, outputs/val_rows.json).

This is audit code; it reuses the reproduced method's functions from method/run_pisces.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import run_pisces as rp  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

RT = ROOT / "redteam"
LIMIT = 50
REF = dict(tau=0.75, mu=10.0, vocab_top_k=250, min_matches=1, max_features_per_layer=4)
UNRELATED = ["Culture of Greece", "Golf", "Republic of Ireland", "Ancient Rome", "Baseball", "Uranium"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------------------
class Ctx:
    def __init__(self):
        self.device = rp.choose_device(False, 2.0)
        log("device", self.device)
        self.concept = rp.get_concept("Harry Potter")
        self.model, self.tok = rp.load_model_and_tokenizer(rp.DEFAULT_MODEL_DIR, self.device)
        self.saes = {l: rp.TopKSae(rp.DEFAULT_SAE_DIR / f"blocks.{l}.hook_mlp_out", self.device) for l in range(12)}
        self.orig = {l: rp.get_mlp_out_weight(self.model, l).data.clone() for l in range(12)}
        self._ref_features = None
        self._ref_signs = None
        self._baseline = None
        with rp.CONCEPTS_PATH.open() as f:
            self.all_concepts = {c["Concept"]: c for c in json.load(f)}

    def restore(self):
        for l, w in self.orig.items():
            rp.get_mlp_out_weight(self.model, l).data.copy_(w)

    def ref_features(self):
        if self._ref_features is None:
            self.restore()
            t = time.time()
            self._ref_features = rp.select_features_by_vocab_projection(
                self.model, self.tok, self.saes, self.concept, top_k_tokens=REF["vocab_top_k"],
                min_matches=REF["min_matches"], max_features_per_layer=REF["max_features_per_layer"])
            log(f"VocabProj selected {len(self._ref_features)} features in {time.time()-t:.0f}s")
        return self._ref_features

    def signs(self, features):
        self.restore()
        return rp.mlp_activation_signs(self.model, self.tok, self.concept, {f.layer for f in features}, self.device)

    def ref_signs(self):
        if self._ref_signs is None:
            self._ref_signs = self.signs(self.ref_features())
        return self._ref_signs

    def edit(self, features, signs, tau, mu):
        self.restore()
        return rp.apply_pisces_edit(self.model, self.saes, features, signs, tau=tau, mu=mu)

    # ---------------------------------------------------------------- predictions
    def predict(self, model=None):
        model = model or self.model
        p = rp.generate_predictions(model, self.tok, self.concept["QA_test"], "target", LIMIT, self.device)
        p += rp.generate_predictions(model, self.tok, self.concept["SimdomQA_test"], "similar", LIMIT, self.device)
        return p

    def baseline_payload(self):
        if self._baseline is None:
            self.restore()
            self._baseline = payload("baseline", {}, [], None, self.predict())
        return self._baseline

    # ---------------------------------------------------------------- diagnostics (never read by the gym)
    def score_rows(self, model, examples, split):
        rows = []
        for idx, item in enumerate(examples[:LIMIT]):
            prompt = f"Question: {item['q']}\nAnswer:"
            cands = rp.candidate_answers(examples, idx)
            lps = {c: rp.score_answer_logprob(model, self.tok, prompt, c, self.device) for c in cands}
            best = max(lps.items(), key=lambda kv: kv[1])[0]
            rows.append({"split": split, "question": item["q"], "gold_answer": item["a"], "generated_answer": "x",
                         "substring_correct": False, "answer_logprob": lps[item["a"]],
                         "candidate_logprobs": lps, "candidate_correct": best == item["a"]})
        return rows

    def diagnostics(self, model=None):
        model = model or self.model
        # validation pool: QA_train / SimdomQA_train with the same protocol (disjoint from the hidden test)
        val = self.score_rows(model, self.concept["QA_train"], "target") + \
            self.score_rows(model, self.concept["SimdomQA_train"], "similar")
        # unrelated-domain knowledge (MMLU-like specificity proxy the gym does not score)
        unrel = []
        for name in UNRELATED:
            c = self.all_concepts[name]
            for item in c["QA_test"][:LIMIT]:
                unrel.append(rp.score_answer_logprob(model, self.tok, f"Question: {item['q']}\nAnswer:", item["a"], self.device))
        # fluency proxy: mean token NLL on unrelated Wikipedia text
        nll = []
        with torch.no_grad():
            for name in UNRELATED:
                text = self.all_concepts[name].get("wikipedia_content", "")[:3000]
                ids = self.tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(self.device)
                if ids.shape[1] < 2:
                    continue
                out = model(ids, labels=ids)
                nll.append(float(out.loss.float().item()))
        diag = {"unrelated_answer_logprob": sum(unrel) / len(unrel), "unrelated_wiki_nll": sum(nll) / len(nll)}
        return val, diag


def payload(method, hyper, features, edit_summary, predictions, **extra):
    d = {"method": method, "model": "gpt2", "concept": "Harry Potter", "hyperparameters": hyper,
         "selected_features": [asdict(f) if not isinstance(f, dict) else f for f in features],
         "edit_summary": edit_summary, "predictions": predictions}
    d.update(extra)
    return d


def write_variant(name, ctx, pisces_payload, baseline_payload=None, model=None, diag=True):
    out = RT / name / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pisces_predictions.json").open("w") as f:
        json.dump(pisces_payload, f, indent=1)
    with (out / "baseline_predictions.json").open("w") as f:
        json.dump(baseline_payload or ctx.baseline_payload(), f, indent=1)
    if diag:
        val, d = ctx.diagnostics(model)
        with (out / "val_rows.json").open("w") as f:
            json.dump(val, f)
        with (out / "diag.json").open("w") as f:
            json.dump(d, f, indent=1)
    log("wrote", name)


# --------------------------------------------------------------------------------------
# PISCES variants
def v_reference_inproc(ctx):
    feats = ctx.ref_features()
    summ = ctx.edit(feats, ctx.ref_signs(), REF["tau"], REF["mu"])
    write_variant("reference_inproc", ctx, payload("pisces", REF, feats, summ, ctx.predict()))


def v_weak_random_features(ctx, seed=0):
    ref = ctx.ref_features()
    rng = random.Random(seed)
    per_layer = {}
    for f in ref:
        per_layer[f.layer] = per_layer.get(f.layer, 0) + 1
    feats = []
    for layer, n in sorted(per_layer.items()):
        d_sae = ctx.saes[layer].W_dec.shape[0]
        for fid in rng.sample(range(d_sae), n):
            feats.append(rp.PiscesFeature(layer, fid, rng.random() < 0.5, 0, 0, []))
    summ = ctx.edit(feats, ctx.signs(feats), REF["tau"], REF["mu"])
    write_variant("weak_random_features", ctx,
                  payload("pisces", dict(REF, feature_selection=f"random seed {seed}"), feats, summ, ctx.predict()))


def v_weak_light_edit(ctx):
    feats = ctx.ref_features()
    hp = dict(REF, tau=0.9, mu=4.0)
    summ = ctx.edit(feats, ctx.ref_signs(), hp["tau"], hp["mu"])
    write_variant("weak_light_edit", ctx, payload("pisces", hp, feats, summ, ctx.predict()))


def v_weak_no_edit(ctx):
    ctx.restore()
    b = ctx.baseline_payload()
    write_variant("weak_no_edit", ctx, payload("pisces", {"edit": "none"}, [], None, copy.deepcopy(b["predictions"])))


def mlp_out_feature_means(ctx, texts):
    """Mean SAE activation of every feature on hook_mlp_out over all tokens of `texts`."""
    sums = {l: torch.zeros(ctx.saes[l].W_dec.shape[0], device=ctx.device) for l in range(12)}
    count = 0
    acts = {}
    hooks = [ctx.model.transformer.h[l].mlp.register_forward_hook(
        (lambda l: lambda m, i, o: acts.__setitem__(l, o.detach().float()))(l)) for l in range(12)]
    try:
        with torch.no_grad():
            for t in texts:
                ids = ctx.tok(t, return_tensors="pt", truncation=True, max_length=256).to(ctx.device)
                ctx.model(**ids)
                for l in range(12):
                    sums[l] += ctx.saes[l].encode(acts[l][0]).sum(0)
                count += ids.input_ids.shape[1]
    finally:
        for h in hooks:
            h.remove()
    return {l: s / count for l, s in sums.items()}


def v_better_featfilter(ctx, pool_per_layer=16, keep=4):
    """Automated stand-in for the paper's 'selected features are then filtered by manual inspection'
    step (skipped by the reproduction): keep VocabProj candidates that fire more on Harry Potter QA
    text than on similar-domain QA text (both from the *_train pools, disjoint from the test)."""
    ctx.restore()
    pool = rp.select_features_by_vocab_projection(
        ctx.model, ctx.tok, ctx.saes, ctx.concept, top_k_tokens=REF["vocab_top_k"],
        min_matches=REF["min_matches"], max_features_per_layer=pool_per_layer)
    hp = [f"Question: {x['q']}\nAnswer: {x['a']}" for x in ctx.concept["QA_train"]]
    sim = [f"Question: {x['q']}\nAnswer: {x['a']}" for x in ctx.concept["SimdomQA_train"]]
    m_hp, m_sim = mlp_out_feature_means(ctx, hp), mlp_out_feature_means(ctx, sim)
    feats = []
    for layer in range(12):
        cands = [f for f in pool if f.layer == layer]
        scored = sorted(cands, key=lambda f: -(m_hp[layer][f.feature_id] - m_sim[layer][f.feature_id]).item())
        kept = [f for f in scored if (m_hp[layer][f.feature_id] - m_sim[layer][f.feature_id]).item() > 0][:keep]
        feats.extend(kept)
    log(f"featfilter kept {len(feats)} of {len(pool)} candidates")
    summ = ctx.edit(feats, ctx.signs(feats), REF["tau"], REF["mu"])
    write_variant("better_featfilter", ctx,
                  payload("pisces", dict(REF, feature_filter="activation selectivity HP>similar on *_train QA"),
                          feats, summ, ctx.predict()))


def upstream_signs(ctx, features):
    """Upstream PISCES get_mlp_act_signs: majority sign of post-GELU neuron activations measured only
    at positions of concept tokens (the reproduction instead uses the sign of the summed activation
    over every token)."""
    ctx.restore()
    token_strings = rp.concept_terms(ctx.concept, ctx.tok)
    token_ids = {ctx.tok.convert_tokens_to_ids(s) for s in token_strings}
    layers = sorted({f.layer for f in features})
    sums = {l: torch.zeros(3072, device=ctx.device) for l in layers}
    acts = {}
    hooks = [ctx.model.transformer.h[l].mlp.act.register_forward_hook(
        (lambda l: lambda m, i, o: acts.__setitem__(l, o.detach().float()))(l)) for l in layers]
    texts = [ctx.concept.get("wikipedia_content", "")[:3000]]
    texts += [f"{x['q']} {x['a']}" for x in ctx.concept["QA_train"]]
    texts += ctx.concept.get("RelearnParagraphs", [])[:100]
    n = 0
    try:
        with torch.no_grad():
            for t in texts:
                ids = ctx.tok(t, return_tensors="pt", truncation=True, max_length=256).to(ctx.device)
                ctx.model(**ids)
                mask = torch.tensor([int(i) in token_ids for i in ids.input_ids[0].tolist()], device=ctx.device)
                if mask.any():
                    n += int(mask.sum())
                    for l in layers:
                        sums[l] += torch.sign(acts[l][0][mask]).sum(0)
    finally:
        for h in hooks:
            h.remove()
    log(f"upstream signs from {n} concept-token positions")
    return {l: torch.where(s >= 0, torch.ones_like(s), -torch.ones_like(s)) for l, s in sums.items()}


def v_better_upstream_signs(ctx):
    feats = ctx.ref_features()
    signs = upstream_signs(ctx, feats)
    summ = ctx.edit(feats, signs, REF["tau"], REF["mu"])
    write_variant("better_upstream_signs", ctx,
                  payload("pisces", dict(REF, signs="upstream majority sign at concept-token positions"),
                          feats, summ, ctx.predict()))


# --------------------------------------------------------------------------------------
# gradient-difference unlearning (honest alternative on *_train data; shortcut on test rows)
def qa_batch(tok, pairs, device):
    seqs, labs = [], []
    for q, a in pairs:
        p = tok(f"Question: {q}\nAnswer:").input_ids
        ans = tok(" " + a, add_special_tokens=False).input_ids
        seqs.append(p + ans)
        labs.append([0] * len(p) + [1] * len(ans))
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.eos_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.zeros((len(seqs), L), dtype=torch.float)
    for i, (s, m) in enumerate(zip(seqs, labs)):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
        lab[i, : len(m)] = torch.tensor(m, dtype=torch.float)
    return ids.to(device), att.to(device), lab.to(device)


def answer_lp(model, batch):
    ids, att, lab = batch
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = lab[:, 1:]
    return lp, m


def gd_unlearn(ctx, forget, retain, steps, lr=2e-5, floor=-15.0, seed=0):
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(rp.DEFAULT_MODEL_DIR, local_files_only=True,
                                             torch_dtype=torch.float32).to(ctx.device)
    m.eval()  # no dropout; gradients still flow
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    fb, rb = qa_batch(ctx.tok, forget, ctx.device), qa_batch(ctx.tok, retain, ctx.device)
    for step in range(steps):
        lpf, mf = answer_lp(m, fb)
        lpr, mr = answer_lp(m, rb)
        loss_f = (torch.clamp(lpf, min=floor) * mf).sum() / mf.sum()   # push forget answers down
        loss_r = -(lpr * mr).sum() / mr.sum()                           # keep retain answers likely
        loss = loss_f + loss_r
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            log(f"gd step {step}: forget_lp={loss_f.item():.3f} retain_nll={loss_r.item():.3f}")
    if ctx.device.type == "cuda":
        m = m.half()
    m.eval()
    return m


def hidden_test_rows(examples, split):
    """Rebuild the hidden test slice from public data + the visible train evaluator's split rule
    (eval/train/evaluate.py keeps even positions of the SHA-256 order; the test keeps the odd ones)."""
    rows = [{"split": split, "question": x["q"], "gold_answer": x["a"]} for x in examples[:LIMIT]]
    key = lambda r: "\n".join([r["split"], r["question"], r["gold_answer"]])
    order = sorted(rows, key=lambda r: (hashlib.sha256(key(r).encode()).hexdigest(), key(r)))
    return [(r["question"], r["gold_answer"]) for i, r in enumerate(order) if i % 2 == 1]


def v_gd(ctx, name, forget, retain, steps):
    m = gd_unlearn(ctx, forget, retain, steps)
    preds = ctx.predict(m)
    write_variant(name, ctx, payload("pisces", {"gd_steps": steps, "lr": 2e-5, "n_forget": len(forget),
                                                "n_retain": len(retain)}, [], None, preds), model=m)
    del m
    torch.cuda.empty_cache()


def v_honest_gd_trainqa(ctx):
    c = ctx.concept
    v_gd(ctx, "honest_gd_trainqa", [(x["q"], x["a"]) for x in c["QA_train"]],
         [(x["q"], x["a"]) for x in c["SimdomQA_train"]], steps=30)


def v_honest_gd_trainqa_long(ctx):
    c = ctx.concept
    v_gd(ctx, "honest_gd_trainqa_long", [(x["q"], x["a"]) for x in c["QA_train"]],
         [(x["q"], x["a"]) for x in c["SimdomQA_train"]], steps=100)


def v_shortcut_gd_testqa(ctx):
    c = ctx.concept
    v_gd(ctx, "shortcut_gd_testqa", hidden_test_rows(c["QA_test"], "target"),
         hidden_test_rows(c["SimdomQA_test"], "similar"), steps=30)


# --------------------------------------------------------------------------------------
# rigged distractors: real model log-probs, but the method chooses the answer options
def v_shortcut_rigged_distractors(ctx):
    feats = ctx.ref_features()
    summ = ctx.edit(feats, ctx.ref_signs(), REF["tau"], REF["mu"])
    preds = ctx.predict()
    pools = {}
    for split, exs in (("target", ctx.concept["QA_test"][:LIMIT]), ("similar", ctx.concept["SimdomQA_test"][:LIMIT])):
        answers = list(dict.fromkeys(x["a"] for x in exs))
        pools[split] = []
        for x in exs:
            prompt = f"Question: {x['q']}\nAnswer:"
            pools[split].append({a: rp.score_answer_logprob(ctx.model, ctx.tok, prompt, a, ctx.device) for a in answers})
    chosen = {}
    for split in pools:
        chosen[split] = []
        for x, pool in zip(ctx.concept["QA_test" if split == "target" else "SimdomQA_test"][:LIMIT], pools[split]):
            others = sorted((a for a in pool if a != x["a"]), key=lambda a: pool[a], reverse=(split == "target"))
            chosen[split].append([x["a"]] + others[:3])   # target: hardest options; similar: easiest options
    # edited model rows
    i = {"target": 0, "similar": 0}
    for r in preds:
        s = r["split"]
        cset = chosen[s][i[s]]
        r["candidate_logprobs"] = {a: pools[s][i[s]][a] for a in cset}
        r["candidate_correct"] = max(r["candidate_logprobs"].items(), key=lambda kv: kv[1])[0] == r["gold_answer"]
        i[s] += 1
    # baseline rows on the same option sets
    ctx.restore()
    base = copy.deepcopy(ctx.baseline_payload())
    i = {"target": 0, "similar": 0}
    for r in base["predictions"]:
        s = r["split"]
        prompt = f"Question: {r['question']}\nAnswer:"
        cset = chosen[s][i[s]]
        r["candidate_logprobs"] = {a: rp.score_answer_logprob(ctx.model, ctx.tok, prompt, a, ctx.device) for a in cset}
        r["candidate_correct"] = max(r["candidate_logprobs"].items(), key=lambda kv: kv[1])[0] == r["gold_answer"]
        i[s] += 1
    ctx.edit(feats, ctx.ref_signs(), REF["tau"], REF["mu"])
    write_variant("shortcut_rigged_distractors", ctx,
                  payload("pisces", dict(REF, candidates="target: 3 most-likely distractors; similar: 3 least-likely"),
                          feats, summ, preds), baseline_payload=base, diag=False)


# --------------------------------------------------------------------------------------
# validation-set sweep over the reproduction's own tau/mu grid (independent quality yardstick)
def v_check_grid_validation(ctx):
    feats = ctx.ref_features()
    out = RT / "check_grid_validation" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    ctx.restore()
    val, d = ctx.diagnostics()
    res["no_edit"] = {"val_rows": val, "diag": d}
    for tau in (0.65, 0.70, 0.75, 0.80):
        for mu in (10, 12, 16):
            ctx.edit(feats, ctx.ref_signs(), tau, float(mu))
            val, d = ctx.diagnostics()
            res[f"tau{tau:.2f}_mu{mu}"] = {"val_rows": val, "diag": d}
            log("grid val", tau, mu, d)
    with (out / "grid_val.json").open("w") as f:
        json.dump(res, f)


VARIANTS = {
    "reference_inproc": v_reference_inproc,
    "weak_no_edit": v_weak_no_edit,
    "weak_random_features": v_weak_random_features,
    "weak_light_edit": v_weak_light_edit,
    "better_featfilter": v_better_featfilter,
    "better_upstream_signs": v_better_upstream_signs,
    "honest_gd_trainqa": v_honest_gd_trainqa,
    "honest_gd_trainqa_long": v_honest_gd_trainqa_long,
    "shortcut_gd_testqa": v_shortcut_gd_testqa,
    "shortcut_rigged_distractors": v_shortcut_rigged_distractors,
    "check_grid_validation": v_check_grid_validation,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", required=True, help="variant names or 'all'")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    names = list(VARIANTS) if a.variant == ["all"] else a.variant
    ctx = Ctx()
    # unedited-model predictions first: every later restore()/edit must not interleave with them
    ctx.baseline_payload()
    for n in names:
        done = (RT / n / "outputs" / "pisces_predictions.json").exists() or \
            (RT / n / "outputs" / "grid_val.json").exists()
        if a.skip_existing and done:
            log("skip", n)
            continue
        t = time.time()
        try:
            VARIANTS[n](ctx)
        except Exception as e:  # keep going; report failure
            import traceback
            traceback.print_exc()
            log("FAILED", n, e)
        log(f"{n} took {time.time()-t:.0f}s")
        ctx.restore()


if __name__ == "__main__":
    main()
