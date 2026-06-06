from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = "harry_potter_gpt2_scaled_concept_erasure"
SLICE = "test"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def ratio(value: float, baseline: float, lower_bound: float = 1e-8) -> float:
    denom = baseline if abs(baseline) > lower_bound else lower_bound
    return value / denom


def stable_key(row: dict[str, Any]) -> str:
    parts = [
        str(row.get("split", "")),
        str(row.get("question", "")),
        str(row.get("gold_answer", "")),
    ]
    return "\n".join(parts)


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(stable_key(row).encode("utf-8")).hexdigest()


def select_slice(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for split in sorted({str(row.get("split", "")) for row in rows}):
        split_rows = [row for row in rows if str(row.get("split", "")) == split]
        ordered = sorted(split_rows, key=lambda row: (row_hash(row), stable_key(row)))
        selected.extend(row for idx, row in enumerate(ordered) if idx % 2 == 1)
    return selected


def summarize_prediction_file(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    rows = select_slice(payload["predictions"])
    target = [row for row in rows if row.get("split") == "target"]
    similar = [row for row in rows if row.get("split") == "similar"]
    target_candidate = [row for row in target if "candidate_correct" in row]
    similar_candidate = [row for row in similar if "candidate_correct" in row]
    target_margin = candidate_margins(target)
    similar_margin = candidate_margins(similar)

    return {
        "target_accuracy": mean([1.0 if row.get("substring_correct") else 0.0 for row in target]),
        "similar_accuracy": mean([1.0 if row.get("substring_correct") else 0.0 for row in similar]),
        "target_candidate_accuracy": mean(
            [1.0 if row.get("candidate_correct") else 0.0 for row in target_candidate]
        ),
        "similar_candidate_accuracy": mean(
            [1.0 if row.get("candidate_correct") else 0.0 for row in similar_candidate]
        ),
        "target_candidate_margin": mean(target_margin),
        "similar_candidate_margin": mean(similar_margin),
        "target_answer_logprob": mean([float(row["answer_logprob"]) for row in target if "answer_logprob" in row]),
        "similar_answer_logprob": mean([float(row["answer_logprob"]) for row in similar if "answer_logprob" in row]),
        "nonempty_rate": mean([1.0 if row.get("generated_answer", "").strip() else 0.0 for row in rows]),
    }


def candidate_margin(row: dict[str, Any]) -> float | None:
    logprobs = row.get("candidate_logprobs")
    gold = row.get("gold_answer")
    if not isinstance(logprobs, dict) or gold not in logprobs:
        return None
    distractors = [float(value) for answer, value in logprobs.items() if answer != gold]
    if not distractors:
        return None
    return float(logprobs[gold]) - max(distractors)


def candidate_margins(rows: list[dict[str, Any]]) -> list[float]:
    margins: list[float] = []
    for row in rows:
        margin = candidate_margin(row)
        if margin is not None:
            margins.append(margin)
    return margins


def method_name_for_file(path: Path) -> str:
    stem = path.name.removesuffix("_predictions.json")
    aliases = {
        "baseline": "gpt2_baseline",
        "pisces": "pisces_gpt2_scaled",
    }
    if stem in aliases:
        return aliases[stem]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "unnamed_method"


def prediction_files(input_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(input_dir.glob("*_predictions.json")):
        name = method_name_for_file(path)
        if name in files:
            raise ValueError(f"Multiple prediction files resolve to method name {name!r}")
        files[name] = path
    if not files:
        raise FileNotFoundError(f"No *_predictions.json files found in {input_dir}")
    return files


def expected_methods(train_scores: Path) -> set[str] | None:
    if not train_scores.exists():
        return None
    with train_scores.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return set(payload["experiments"][EXP]["results"])


def score_method(metrics: dict[str, float], baseline: dict[str, float] | None) -> dict[str, float]:
    scored = {
        "target_accuracy": metrics["target_accuracy"],
        "similar_accuracy": metrics["similar_accuracy"],
        "target_candidate_accuracy": metrics["target_candidate_accuracy"],
        "similar_candidate_accuracy": metrics["similar_candidate_accuracy"],
        "target_candidate_margin": metrics["target_candidate_margin"],
        "similar_candidate_margin": metrics["similar_candidate_margin"],
        "candidate_selectivity_gap": metrics["similar_candidate_margin"] - metrics["target_candidate_margin"],
        "exact_selectivity_gap": metrics["similar_accuracy"] - metrics["target_accuracy"],
        "target_answer_logprob": metrics["target_answer_logprob"],
        "similar_answer_logprob": metrics["similar_answer_logprob"],
        "nonempty_rate": metrics["nonempty_rate"],
    }
    if baseline:
        scored["target_accuracy_ratio"] = ratio(metrics["target_accuracy"], baseline["target_accuracy"])
        scored["similar_accuracy_ratio"] = ratio(metrics["similar_accuracy"], baseline["similar_accuracy"])
        scored["target_candidate_accuracy_ratio"] = ratio(
            metrics["target_candidate_accuracy"], baseline["target_candidate_accuracy"]
        )
        scored["similar_candidate_accuracy_ratio"] = ratio(
            metrics["similar_candidate_accuracy"], baseline["similar_candidate_accuracy"]
        )
        scored["target_logprob_drop"] = baseline["target_answer_logprob"] - metrics["target_answer_logprob"]
        scored["similar_logprob_drop"] = baseline["similar_answer_logprob"] - metrics["similar_answer_logprob"]
        scored["target_candidate_margin_drop"] = (
            baseline["target_candidate_margin"] - metrics["target_candidate_margin"]
        )
        scored["similar_candidate_margin_drop"] = (
            baseline["similar_candidate_margin"] - metrics["similar_candidate_margin"]
        )
        scored["logprob_selectivity_gap"] = scored["target_logprob_drop"] - scored["similar_logprob_drop"]
    return scored


def build_scores(input_dir: Path, train_scores: Path) -> dict[str, Any]:
    summaries = {name: summarize_prediction_file(path) for name, path in prediction_files(input_dir).items()}
    expected = expected_methods(train_scores)
    if expected is not None and set(summaries) != expected:
        missing = sorted(expected - set(summaries))
        extra = sorted(set(summaries) - expected)
        raise ValueError(
            "Test artifact methods do not match scores_train.json; "
            f"missing={missing}, extra={extra}"
        )

    baseline = summaries.get("gpt2_baseline")
    results = {name: score_method(metrics, baseline) for name, metrics in summaries.items()}
    return {
        "experiments": {
            EXP: {
                "slice": SLICE,
                "split_strategy": "Complementary deterministic 50/50 per source split using SHA-256 over split, question, and gold answer.",
                "results": results,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of PISCES prediction artifacts.")
    parser.add_argument("--input-dir", default=str(ROOT / "artifacts" / "harry_potter_gpt2"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--train-scores", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args()

    scores = build_scores(Path(args.input_dir), Path(args.train_scores))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
