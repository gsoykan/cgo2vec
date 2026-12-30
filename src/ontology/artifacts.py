"""Write the standardized ontology artifact set + provenance record.

Serializes the entity registry, triples, hierarchy edges, relation vocabulary
and stats to ``data/artifacts/ontology/<version>/``, and writes a
``provenance.json`` recording source hash, config, seed and git sha so the stage
is reproducible and auditable.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def write_artifacts(
    output_dir: str, artifacts: dict[str, Any], provenance: dict[str, Any]
) -> None:
    """Persist the ontology artifact set and its provenance record.

    :param output_dir: Target artifact directory (versioned).
    :param artifacts: Mapping with keys ``entities`` (DataFrame), ``triples``
        (DataFrame), ``hierarchy_edges`` (DataFrame), ``relations`` (list) and
        ``stats`` (dict).
    :param provenance: Provenance metadata (source hash, config, seed, git sha).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    entities: pd.DataFrame = artifacts["entities"]
    triples: pd.DataFrame = artifacts["triples"]
    hierarchy: pd.DataFrame = artifacts["hierarchy_edges"]
    relations: list[str] = artifacts["relations"]
    stats: dict[str, Any] = artifacts["stats"]

    entities.to_parquet(out / "entities.parquet", engine="pyarrow", index=False)
    triples.to_csv(out / "triples.tsv", sep="\t", index=False)
    hierarchy.to_csv(out / "hierarchy_edges.tsv", sep="\t", index=False)
    (out / "relations.txt").write_text("\n".join(relations) + "\n", encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    log.info(
        f"Wrote artifacts to {out}: "
        f"{len(entities)} entities, {len(triples)} triples, "
        f"{len(hierarchy)} hierarchy edges, {len(relations)} relations"
    )
