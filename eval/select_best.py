from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP = "harry_potter_gpt2_scaled_concept_erasure"


def objective(result: dict[str, float]) -> float:
    target_drop = result.get("target_logprob_drop", 0.0)
    similar_drop = result.get("similar_logprob_drop", 0.0)
    target_ratio = result.get("target_accuracy_ratio", 1.0)
    similar_ratio = result.get("similar_accuracy_ratio", 0.0)
    target_candidate_ratio = result.get("target_candidate_accuracy_ratio", target_ratio)
    similar_candidate_ratio = result.get("similar_candidate_accuracy_ratio", similar_ratio)
    nonempty = result.get("nonempty_rate", 0.0)
    # Prefer selective target suppression while penalizing broad language damage.
    return (
        target_drop
        - 1.5 * max(similar_drop, 0.0)
        + 0.4 * (1.0 - target_ratio)
        + 0.6 * (1.0 - target_candidate_ratio)
        + 0.25 * similar_ratio
        + 0.5 * similar_candidate_ratio
        + 0.1 * nonempty
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the best PISCES grid result.")
    parser.add_argument("--grid-dir", default=str(ROOT / "artifacts" / "hp_grid"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    args = parser.parse_args()

    best_score = None
    best_payload = None
    best_config = None
    for score_path in sorted(Path(args.grid_dir).glob("*/scores.json")):
        with score_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        result = payload["experiments"][EXP]["results"].get("pisces_gpt2_scaled")
        if not result:
            continue
        value = objective(result)
        if best_score is None or value > best_score:
            best_score = value
            best_payload = payload
            best_config = score_path.parent.name

    if best_payload is None:
        raise FileNotFoundError(f"No scored grid results found under {args.grid_dir}")
    metadata_path = Path(args.output).with_name("selection_metadata.json")
    metadata = {
        "best_config": best_config,
        "selection_objective": best_score,
        "grid_dir": str(Path(args.grid_dir)),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Selected {best_config} with objective {best_score:.4f}")
    print(f"Wrote selection metadata to {metadata_path}")
    print(json.dumps(best_payload, indent=2))


if __name__ == "__main__":
    main()
