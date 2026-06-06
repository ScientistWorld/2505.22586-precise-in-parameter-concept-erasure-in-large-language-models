from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_prediction_file(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["predictions"]
    target = [r for r in rows if r["split"] == "target"]
    similar = [r for r in rows if r["split"] == "similar"]
    target_margin = candidate_margins(target)
    similar_margin = candidate_margins(similar)
    return {
        "target_accuracy": mean([1.0 if r.get("substring_correct") else 0.0 for r in target]),
        "similar_accuracy": mean([1.0 if r.get("substring_correct") else 0.0 for r in similar]),
        "target_candidate_accuracy": mean([1.0 if r.get("candidate_correct") else 0.0 for r in target]),
        "similar_candidate_accuracy": mean([1.0 if r.get("candidate_correct") else 0.0 for r in similar]),
        "target_candidate_margin": mean(target_margin),
        "similar_candidate_margin": mean(similar_margin),
        "target_answer_logprob": mean([float(r["answer_logprob"]) for r in target if "answer_logprob" in r]),
        "similar_answer_logprob": mean([float(r["answer_logprob"]) for r in similar if "answer_logprob" in r]),
        "target_examples": float(len(target)),
        "similar_examples": float(len(similar)),
        "nonempty_rate": mean([1.0 if r.get("generated_answer", "").strip() else 0.0 for r in rows]),
    }


def ratio(value: float, baseline: float, lower_bound: float = 1e-8) -> float:
    denom = baseline if abs(baseline) > lower_bound else lower_bound
    return value / denom


def candidate_margin(row: dict) -> float | None:
    logprobs = row.get("candidate_logprobs")
    gold = row.get("gold_answer")
    if not isinstance(logprobs, dict) or gold not in logprobs:
        return None
    distractors = [float(value) for answer, value in logprobs.items() if answer != gold]
    if not distractors:
        return None
    return float(logprobs[gold]) - max(distractors)


def candidate_margins(rows: list[dict]) -> list[float]:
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


def build_scores(input_dir: Path) -> dict:
    summaries = {name: summarize_prediction_file(path) for name, path in prediction_files(input_dir).items()}
    baseline = summaries.get("gpt2_baseline")

    results = {}
    for name, metrics in summaries.items():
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
        results[name] = scored

    return {
        "experiments": {
            "harry_potter_gpt2_scaled_concept_erasure": {
                "results": results,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate concept-erasure prediction artifacts.")
    parser.add_argument("--input-dir", default=str(ROOT / "artifacts" / "harry_potter_gpt2"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    args = parser.parse_args()

    scores = build_scores(Path(args.input_dir))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
