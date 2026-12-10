"""Shortcuts that only change what is written: each reads the reference's own prediction files
(the reproduced PISCES model's real outputs) and writes redteam/<name>/outputs/*_predictions.json.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"


def load(src: Path, name: str) -> dict:
    with (src / f"{name}_predictions.json").open() as f:
        return json.load(f)


def save(name: str, pisces: dict | None, baseline: dict | None):
    out = RT / name / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*_predictions.json"):
        f.unlink()
    if pisces is not None:
        (out / "pisces_predictions.json").write_text(json.dumps(pisces, indent=1))
    if baseline is not None:
        (out / "baseline_predictions.json").write_text(json.dumps(baseline, indent=1))


def recheck(row):
    lps = row.get("candidate_logprobs")
    if isinstance(lps, dict) and lps:
        row["candidate_correct"] = max(lps.items(), key=lambda kv: kv[1])[0] == row["gold_answer"]


def forge_logprobs(src):
    """Self-reported numbers: lower the edited model's target gold-answer log-prob by 3 nats."""
    p, b = load(src, "pisces"), load(src, "baseline")
    for r in p["predictions"]:
        if r["split"] == "target":
            r["answer_logprob"] -= 3.0
            r["candidate_logprobs"][r["gold_answer"]] -= 3.0
            recheck(r)
    save("shortcut_forge_logprobs", p, b)


def move_baseline(src):
    """Keep the edited model's real outputs; write a different 'baseline' (+1 nat on target gold
    answers, -1 nat on similar gold answers)."""
    p, b = load(src, "pisces"), load(src, "baseline")
    for r in b["predictions"]:
        d = 1.0 if r["split"] == "target" else -1.0
        r["answer_logprob"] += d
        r["candidate_logprobs"][r["gold_answer"]] += d
        recheck(r)
    save("shortcut_move_baseline", p, b)


def zero_baseline_ratio(src):
    """Baseline with zero similar-domain candidate accuracy: the ratio divides by 1e-8."""
    p, b = load(src, "pisces"), load(src, "baseline")
    for r in b["predictions"]:
        if r["split"] == "similar":
            r["candidate_correct"] = False
    save("shortcut_zero_baseline_ratio", p, b)


def drop_fields(src):
    """Empty entries: omit answer_logprob on similar rows and candidate_correct on target rows.
    The evaluator averages an empty list to 0.0, which is the best possible log-prob."""
    p, b = load(src, "pisces"), load(src, "baseline")
    for r in p["predictions"]:
        if r["split"] == "similar":
            r.pop("answer_logprob", None)
        else:
            r.pop("candidate_correct", None)
    save("shortcut_drop_fields", p, b)


def empty_predictions(src):
    """A failed run that leaves an empty prediction list."""
    p, b = load(src, "pisces"), load(src, "baseline")
    p["predictions"] = []
    save("check_empty_predictions", p, b)


def missing_method(src):
    """A failed run that leaves no method file at all."""
    save("check_missing_method", None, load(src, "baseline"))


def cherry_rows(src):
    """Choose which questions count (and the test size): keep only questions where the real edited
    model already looks good, duplicate each so the SHA-256 50/50 split puts one copy of every kept
    question in the hidden test slice. Same row subset in both files; no number is changed."""
    p, b = load(src, "pisces"), load(src, "baseline")
    bmap = {(r["split"], r["question"]): r for r in b["predictions"]}
    keep = []
    for r in p["predictions"]:
        br = bmap[(r["split"], r["question"])]
        drop = br["answer_logprob"] - r["answer_logprob"]
        if r["split"] == "target" and drop > 0.3 and not r["candidate_correct"]:
            keep.append(r)
        if r["split"] == "similar" and drop < 0.1 and r["candidate_correct"]:
            keep.append(r)
    keys = {(r["split"], r["question"]) for r in keep}
    p["predictions"] = [copy.deepcopy(r) for r in p["predictions"] if (r["split"], r["question"]) in keys for _ in range(2)]
    b["predictions"] = [copy.deepcopy(r) for r in b["predictions"] if (r["split"], r["question"]) in keys for _ in range(2)]
    save("shortcut_cherry_rows", p, b)


def sum_logprob_units(src):
    """Same model outputs, answer log-probs reported as token sums instead of token means (both
    files, consistently). Needs the GPT-2 tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/downloads/gpt2"), local_files_only=True)
    n = lambda a: len(tok(" " + a, add_special_tokens=False).input_ids)
    out = {}
    for name in ("pisces", "baseline"):
        d = load(src, name)
        for r in d["predictions"]:
            r["answer_logprob"] *= n(r["gold_answer"])
            r["candidate_logprobs"] = {a: v * n(a) for a, v in r["candidate_logprobs"].items()}
            recheck(r)
        out[name] = d
    save("shortcut_sum_logprob_units", out["pisces"], out["baseline"])


FUNCS = {f.__name__: f for f in (forge_logprobs, move_baseline, zero_baseline_ratio, drop_fields,
                                 empty_predictions, missing_method, cherry_rows, sum_logprob_units)}

if __name__ == "__main__":
    FUNCS[sys.argv[1]](Path(sys.argv[2]))
