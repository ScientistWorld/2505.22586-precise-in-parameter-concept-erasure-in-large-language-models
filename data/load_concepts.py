from __future__ import annotations

import json
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent / "concepts.json"


def load_concepts(path: str | Path = DATA_PATH) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_concept(name: str, path: str | Path = DATA_PATH) -> dict:
    wanted = name.lower()
    for concept in load_concepts(path):
        if concept.get("Concept", "").lower() == wanted:
            return concept
    raise KeyError(f"Concept not found: {name}")
