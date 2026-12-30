"""Tests for Stage A — build_ontology."""

from pathlib import Path

import hydra
import pandas as pd
import rootutils
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from src.ontology.pipeline import OntologyBuilder

CGO_NS = "https://www.tno.nl/agrifood/ontology/common-greenhouse-ontology#"
FIXTURE = Path(__file__).parent / "fixtures" / "mini.ttl"
ENTITY_COLUMNS = ["entity_id", "iri", "local_name", "kind", "label", "comment", "definition"]


def test_build_ontology_config() -> None:
    """The root config composes and instantiates an OntologyBuilder."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="build_ontology.yaml", return_hydra_config=True, overrides=[])
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.ontology._target_ == "src.ontology.pipeline.OntologyBuilder"
        assert isinstance(hydra.utils.instantiate(cfg.ontology), OntologyBuilder)
    GlobalHydra.instance().clear()


def test_ontology_artifacts(tmp_path: Path) -> None:
    """Running the builder on mini.ttl writes the full artifact contract."""
    out = tmp_path / "onto"
    builder = OntologyBuilder(
        source_path=str(FIXTURE), output_dir=str(out), version="test", namespace=CGO_NS
    )
    stats = builder.build(seed=42)

    for name in [
        "entities.parquet",
        "triples.tsv",
        "hierarchy_edges.tsv",
        "relations.txt",
        "stats.json",
        "provenance.json",
    ]:
        assert (out / name).is_file(), f"missing artifact: {name}"

    registry = pd.read_parquet(out / "entities.parquet")
    assert list(registry.columns) == ENTITY_COLUMNS
    assert registry["entity_id"].tolist() == list(range(len(registry)))
    # 7 classes + 1 object_property + 1 data_property + 1 individual
    assert len(registry) == 10
    assert stats["registry"]["by_kind"]["class"] == 7
    assert stats["registry"]["by_kind"]["individual"] == 1

    air_heater = registry[registry["local_name"] == "AirHeater"].iloc[0]
    assert air_heater["kind"] == "class"
    assert air_heater["label"] == "Air Heater"

    hierarchy = pd.read_csv(out / "hierarchy_edges.tsv", sep="\t")
    # named subClassOf edges only (the blank-node restriction parent is excluded)
    assert len(hierarchy) == 4
    assert (hierarchy["relation"] == "subClassOf").all()


def test_provenance(tmp_path: Path) -> None:
    """The provenance record captures source hash, seed and stage."""
    import json

    out = tmp_path / "onto"
    OntologyBuilder(
        source_path=str(FIXTURE), output_dir=str(out), version="test", namespace=CGO_NS
    ).build(seed=7)
    provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["seed"] == 7
    assert provenance["source"]["sha256"]
    assert provenance["stage"] == "ontology"
