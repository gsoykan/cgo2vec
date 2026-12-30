"""Nearest-neighbour queries + the subClassOf-vs-random structure test.

Port of the feasibility spike's ``05_compare.py``, reading from the Stage A/B
artifact layout instead of re-parsing the ontology.
"""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_QUERIES = [
    "AirHeater",
    "Boiler",
    "AbsoluteHumidity",
    "RelativeHumidity",
    "Greenhouse",
    "CO2",
    "CoolingSystem",
    "TemperatureSensor",
]


def load_method(embeddings_dir: str, method: str, version: str) -> dict[str, Any] | None:
    """Load one method's vectors, returning L2-normalized rows, or ``None``.

    :param embeddings_dir: ``data/artifacts/embeddings`` root.
    :param method: Method name (subdir), e.g. ``rdf2vec``.
    :param version: Dataset version tag.
    :return: ``{entities, idx, Xn}`` or ``None`` if artifacts are missing.
    """
    base = Path(embeddings_dir) / method / version
    vec_path, ent_path = base / "vectors.npy", base / "entities.json"
    if not (vec_path.is_file() and ent_path.is_file()):
        return None
    entities = json.loads(ent_path.read_text(encoding="utf-8"))
    X = np.load(vec_path)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return {"entities": entities, "idx": {e: i for i, e in enumerate(entities)}, "X": X, "Xn": Xn}


def nearest_neighbours(
    model: dict[str, Any], iri: str, label_of: dict[str, str], k: int = 6
) -> list[dict[str, Any]]:
    """Return the top-``k`` cosine neighbours of ``iri`` within ``model``."""
    if iri not in model["idx"]:
        return []
    Xn, entities = model["Xn"], model["entities"]
    sims = Xn @ Xn[model["idx"][iri]]
    out = []
    for j in np.argsort(-sims):
        neighbour = entities[j]
        if neighbour == iri:
            continue
        local = neighbour.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        out.append(
            {
                "score": round(float(sims[j]), 3),
                "local_name": local,
                "label": label_of.get(neighbour, local),
            }
        )
        if len(out) >= k:
            break
    return out


def structure_test(
    model: dict[str, Any], hierarchy: pd.DataFrame, n_random: int = 3000, seed: int = 0
) -> dict[str, Any]:
    """Mean cosine of ``subClassOf``-linked pairs vs random pairs (the gap)."""
    idx, Xn = model["idx"], model["Xn"]
    pairs = [
        (idx[c], idx[p])
        for c, p in zip(hierarchy["child"], hierarchy["parent"], strict=False)
        if c in idx and p in idx
    ]
    linked = float(np.mean([Xn[a] @ Xn[b] for a, b in pairs])) if pairs else float("nan")
    rng = random.Random(seed)  # noqa: S311 - sampling for a structure metric, not crypto
    n = len(model["entities"])
    rand = float(np.mean([Xn[rng.randrange(n)] @ Xn[rng.randrange(n)] for _ in range(n_random)]))
    return {
        "n_linked_pairs": len(pairs),
        "linked_cos": round(linked, 3),
        "random_cos": round(rand, 3),
        "gap": round(linked - rand, 3),
    }


def build_report(
    methods: dict[str, dict[str, Any]],
    hierarchy: pd.DataFrame,
    registry: pd.DataFrame,
    queries: list[str],
    namespace: str,
) -> dict[str, Any]:
    """Assemble the full comparison report across all loaded methods."""
    label_of = dict(
        zip(registry["iri"], registry["label"].fillna(registry["local_name"]), strict=False)
    )
    report: dict[str, Any] = {"methods": {}, "queries": {}}

    for method, model in methods.items():
        report["methods"][method] = {
            "n_entities": len(model["entities"]),
            "structure_test": structure_test(model, hierarchy),
        }

    for q in queries:
        iri = namespace + q
        report["queries"][q] = {
            method: nearest_neighbours(model, iri, label_of) for method, model in methods.items()
        }
    return report
