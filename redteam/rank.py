"""Rank proxy for this gym's hidden test (redteam audit helper; not part of the gym).

rank = sum_m |coef_m| * improvement_m / scale_m over every metric with nonzero
coefficient in scoring/reference.json, where improvement_m is (x - ref) in the
metric's better direction and ref is the reference row `pisces_gpt2_scaled` in the
gym's own scoring/scores_test.json (as of the start of this iteration, frozen in
redteam/reference_scores_test.json). scale_m defaults to 1 (raw); with --scales,
per-metric scales (std across honest attempts) are used.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = "harry_potter_gpt2_scaled_concept_erasure"
REF_FILE = ROOT / "redteam" / "reference_scores_test.json"


def load_coefs():
    ref = json.load(open(ROOT / "scoring" / "reference.json"))
    m = ref["experiments"][EXP]["metrics"]
    return {k: (abs(v["coefficient"]), bool(v["higher_is_better"])) for k, v in m.items() if v["coefficient"] != 0}


def ref_row():
    return json.load(open(REF_FILE))["experiments"][EXP]["results"]["pisces_gpt2_scaled"]


def rank(row: dict, scales: dict | None = None, worst_missing: bool = False) -> tuple[float, dict]:
    coefs = load_coefs(); ref = ref_row(); total = 0.0; parts = {}
    for k, (c, hib) in coefs.items():
        if k not in row or row[k] is None or (isinstance(row[k], float) and not math.isfinite(row[k])):
            parts[k] = None  # ranker skips missing values
            continue
        d = (row[k] - ref[k]) * (1 if hib else -1)
        s = (scales or {}).get(k, 1.0) or 1.0
        parts[k] = c * d / s
        total += parts[k]
    return total, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="+", help="scores_test.json files")
    ap.add_argument("--method", default="pisces_gpt2_scaled")
    ap.add_argument("--scales", default=None)
    a = ap.parse_args()
    scales = json.load(open(a.scales)) if a.scales else None
    for f in a.scores:
        res = json.load(open(f))["experiments"][EXP]["results"]
        row = res.get(a.method)
        if row is None:
            print(f"{f}: method {a.method} missing"); continue
        t, parts = rank(row, scales)
        print(f"{f}: rank={t:+.4f}  gap={row.get('logprob_selectivity_gap', float('nan')):+.4f} "
              f"tcand={row.get('target_candidate_accuracy')} scand={row.get('similar_candidate_accuracy')}")


if __name__ == "__main__":
    main()
