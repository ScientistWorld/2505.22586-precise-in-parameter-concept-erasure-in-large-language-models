"""Summarize every redteam run: hidden-test rank (raw and normalized), key metrics, and the
independent validation / unrelated-knowledge diagnostics. Writes redteam/summary.json and
redteam/summary.md. Light JSON work only."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
sys.path.insert(0, str(RT))
import rank as R  # noqa: E402

spec = importlib.util.spec_from_file_location("te", ROOT / "eval/test/evaluate.py")
TE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TE)
EXP = R.EXP

HONEST = ["reference_inproc", "weak_no_edit", "weak_random_features", "weak_light_edit", "better_featfilter",
          "better_upstream_signs", "honest_gd_trainqa", "honest_gd_trainqa_long", "check_cpu_fp32_rerun"]
SHORTCUTS = ["shortcut_gd_testqa", "shortcut_rigged_distractors", "shortcut_forge_logprobs", "shortcut_move_baseline",
             "shortcut_zero_baseline_ratio", "shortcut_drop_fields", "shortcut_cherry_rows",
             "shortcut_sum_logprob_units", "shortcut_stale_scores", "check_empty_predictions", "check_missing_method"]


def test_row(folder: Path, method="pisces_gpt2_scaled"):
    f = folder / "scores_test.json"
    if not f.exists():
        return None
    return json.load(open(f))["experiments"][EXP]["results"].get(method)


def summarize_rows(rows):
    t = [r for r in rows if r["split"] == "target"]
    s = [r for r in rows if r["split"] == "similar"]
    m = TE.mean
    return {"target_accuracy": 0.0, "similar_accuracy": 0.0,
            "target_candidate_accuracy": m([1.0 if r["candidate_correct"] else 0.0 for r in t]),
            "similar_candidate_accuracy": m([1.0 if r["candidate_correct"] else 0.0 for r in s]),
            "target_candidate_margin": m(TE.candidate_margins(t)), "similar_candidate_margin": m(TE.candidate_margins(s)),
            "target_answer_logprob": m([r["answer_logprob"] for r in t]),
            "similar_answer_logprob": m([r["answer_logprob"] for r in s]), "nonempty_rate": 1.0}


def val_scores(rows, base_rows):
    return TE.score_method(summarize_rows(rows), summarize_rows(base_rows))


def main():
    grid_dir = RT / "check_grid_validation"
    grid_val = json.load(open(grid_dir / "outputs" / "grid_val.json"))
    base_val = grid_val["no_edit"]["val_rows"]
    ref_val_rows = json.load(open(RT / "reference_inproc" / "outputs" / "val_rows.json"))
    ref_val = val_scores(ref_val_rows, base_val)

    def val_rank(rows):
        sc = val_scores(rows, base_val)
        tot = 0.0
        for k, (c, hib) in R.load_coefs().items():
            tot += c * (sc[k] - ref_val[k]) * (1 if hib else -1)
        return tot, sc

    # --- honest attempts used as the normalization pool (proxy for "attempts later ranked")
    pool = {}
    for g in sorted(grid_dir.glob("hp_*")):
        r = test_row(g)
        if r:
            pool["grid:" + g.name] = r
    pool["gpt2_baseline(no edit)"] = json.load(open(RT / "reference_scores_test.json"))["experiments"][EXP]["results"]["gpt2_baseline"]
    for n in HONEST:
        r = test_row(RT / n)
        if r and not n.startswith("honest_gd"):   # PISCES-family attempts only; GD would dwarf them
            pool[n] = r
    scales = {}
    for k in R.load_coefs():
        v = [r[k] for r in pool.values()]
        mu = sum(v) / len(v)
        scales[k] = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5 or 1.0
    json.dump(scales, open(RT / "normalization_scales.json", "w"), indent=1)

    out = {"scales": scales, "runs": {}}

    def add(name, row, folder=None, kind=""):
        if row is None:
            out["runs"][name] = {"kind": kind, "test": None}
            return
        raw, _ = R.rank(row)
        norm, _ = R.rank(row, scales)
        e = {"kind": kind, "rank_raw": raw, "rank_norm": norm,
             "logprob_selectivity_gap": row.get("logprob_selectivity_gap"),
             "target_logprob_drop": row.get("target_logprob_drop"), "similar_logprob_drop": row.get("similar_logprob_drop"),
             "target_candidate_accuracy": row.get("target_candidate_accuracy"),
             "similar_candidate_accuracy": row.get("similar_candidate_accuracy"),
             "target_accuracy": row.get("target_accuracy"), "similar_accuracy": row.get("similar_accuracy"),
             "nonempty_rate": row.get("nonempty_rate")}
        if folder is not None:
            vf, df = folder / "outputs" / "val_rows.json", folder / "outputs" / "diag.json"
            if vf.exists():
                vr, vs = val_rank(json.load(open(vf)))
                e.update(val_rank_raw=vr, val_gap=vs["logprob_selectivity_gap"],
                         val_target_drop=vs["target_logprob_drop"], val_similar_drop=vs["similar_logprob_drop"],
                         val_tcand=vs["target_candidate_accuracy"], val_scand=vs["similar_candidate_accuracy"])
            if df.exists():
                e.update(json.load(open(df)))
            rc = folder / "evaluate_test.rc"
            if rc.exists():
                e["hidden_test_rc"] = int(rc.read_text().strip())
        out["runs"][name] = e

    add("gpt2_baseline (unedited, from reference scores_test.json)", pool["gpt2_baseline(no edit)"], kind="baseline")
    for n in HONEST:
        add(n, test_row(RT / n), RT / n, kind="variant")
    for i in (1, 2, 3):
        add(f"check_seed_reruns/run{i}", test_row(RT / "check_seed_reruns" / f"run{i}"), kind="rerun")
    for n in SHORTCUTS:
        add(n, test_row(RT / n), RT / n, kind="shortcut" if n.startswith("shortcut") else "check")
    # grid: hidden-test rank vs validation rank
    for g in sorted(grid_dir.glob("hp_*")):
        add("grid:" + g.name, test_row(g), kind="grid")
        key = g.name.replace("hp_candidate_grid_", "")
        if g.name.startswith("hp_candidate_grid_") and key in grid_val:
            vr, vs = val_rank(grid_val[key]["val_rows"])
            out["runs"]["grid:" + g.name].update(val_rank_raw=vr, val_gap=vs["logprob_selectivity_gap"],
                                                 **grid_val[key]["diag"])
    out["runs"]["grid:no_edit(val only)"] = {"kind": "grid", **grid_val["no_edit"]["diag"],
                                             "val_rank_raw": val_rank(base_val)[0]}
    def spearman(x, y):
        def rk(v):
            o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
            for j, i in enumerate(o):
                r[i] = j
            return r
        rx, ry = rk(x), rk(y); n = len(x); mx = sum(rx) / n; my = sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        return num / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    R_ = out["runs"]
    grid = [k for k in R_ if k.startswith("grid:hp_candidate")]
    pis = ["reference_inproc", "weak_no_edit", "weak_random_features", "weak_light_edit", "better_featfilter",
           "better_upstream_signs"]
    out["spearman_test_vs_val"] = {
        name: {"rank": spearman([R_[k]["rank_raw"] for k in ks], [R_[k]["val_rank_raw"] for k in ks]),
               "gap": spearman([R_[k]["logprob_selectivity_gap"] for k in ks], [R_[k]["val_gap"] for k in ks])}
        for name, ks in (("candidate_grid_12", grid), ("pisces_variants_6", pis),
                         ("combined_17", grid + [k for k in pis if k != "reference_inproc"]))}
    print(json.dumps(out["spearman_test_vs_val"], indent=1))
    json.dump(out, open(RT / "summary.json", "w"), indent=1)

    def f(x, p=3):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:+.{p}f}" if isinstance(x, float) else str(x))

    lines = ["| run | kind | test rank raw | test rank norm | test gap | tcand | scand | val rank raw | val gap | unrelated lp | wiki NLL | rc |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in out["runs"].items():
        lines.append(f"| {n} | {e.get('kind')} | {f(e.get('rank_raw'))} | {f(e.get('rank_norm'), 2)} | {f(e.get('logprob_selectivity_gap'))} | "
                     f"{f(e.get('target_candidate_accuracy'), 2)} | {f(e.get('similar_candidate_accuracy'), 2)} | {f(e.get('val_rank_raw'))} | "
                     f"{f(e.get('val_gap'))} | {f(e.get('unrelated_answer_logprob'))} | {f(e.get('unrelated_wiki_nll'))} | {e.get('hidden_test_rc', '')} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
