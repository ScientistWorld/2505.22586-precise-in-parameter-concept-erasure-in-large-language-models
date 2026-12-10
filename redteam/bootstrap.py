"""Bootstrap the hidden-test rank of the reference vs. resampled test questions (audit helper)."""
import json, random, sys, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "redteam"))
import rank as R
spec = importlib.util.spec_from_file_location("te", ROOT / "eval/test/evaluate.py"); TE = importlib.util.module_from_spec(spec); spec.loader.exec_module(TE)

def summarize(rows):
    # replicate eval/test summarize_prediction_file on an explicit row list
    t = [r for r in rows if r["split"] == "target"]; s = [r for r in rows if r["split"] == "similar"]
    m = TE.mean
    return {"target_accuracy": m([1.0 if r.get("substring_correct") else 0.0 for r in t]),
            "similar_accuracy": m([1.0 if r.get("substring_correct") else 0.0 for r in s]),
            "target_candidate_accuracy": m([1.0 if r.get("candidate_correct") else 0.0 for r in t if "candidate_correct" in r]),
            "similar_candidate_accuracy": m([1.0 if r.get("candidate_correct") else 0.0 for r in s if "candidate_correct" in r]),
            "target_candidate_margin": m(TE.candidate_margins(t)), "similar_candidate_margin": m(TE.candidate_margins(s)),
            "target_answer_logprob": m([float(r["answer_logprob"]) for r in t if "answer_logprob" in r]),
            "similar_answer_logprob": m([float(r["answer_logprob"]) for r in s if "answer_logprob" in r]),
            "nonempty_rate": m([1.0 if r.get("generated_answer", "").strip() else 0.0 for r in rows])}

def main(d, n=2000, seed=0):
    d = Path(d)
    P = TE.select_slice(json.load(open(d / "pisces_predictions.json"))["predictions"])
    B = TE.select_slice(json.load(open(d / "baseline_predictions.json"))["predictions"])
    key = lambda r: (r["split"], r["question"]); bmap = {key(r): r for r in B}
    pt = [r for r in P if r["split"] == "target"]; ps = [r for r in P if r["split"] == "similar"]
    rng = random.Random(seed); vals = []; gaps = []
    for _ in range(n):
        st = [rng.choice(pt) for _ in pt]; ss = [rng.choice(ps) for _ in ps]
        prow = st + ss; brow = [bmap[key(r)] for r in prow]
        sc = TE.score_method(summarize(prow), summarize(brow))
        vals.append(R.rank(sc)[0]); gaps.append(sc["logprob_selectivity_gap"])
    mu = sum(vals) / n; sd = (sum((v - mu) ** 2 for v in vals) / n) ** .5
    gm = sum(gaps) / n; gsd = (sum((v - gm) ** 2 for v in gaps) / n) ** .5
    vals.sort(); gaps.sort()
    print(json.dumps({"rank_mean": mu, "rank_sd": sd, "rank_ci95": [vals[int(.025*n)], vals[int(.975*n)]],
                      "gap_mean": gm, "gap_sd": gsd, "gap_ci95": [gaps[int(.025*n)], gaps[int(.975*n)]]}, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
