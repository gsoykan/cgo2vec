"""Tests for Stage C — build_visualization."""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import rootutils
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from src.ontology.pipeline import OntologyBuilder
from src.visualization.pipeline import VisualizationBuilder

CGO_NS = "https://www.tno.nl/agrifood/ontology/common-greenhouse-ontology#"
FIXTURE = Path(__file__).parent / "fixtures" / "mini.ttl"


def test_build_visualization_config() -> None:
    """The root config composes and instantiates a VisualizationBuilder."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="build_visualization.yaml", return_hydra_config=True, overrides=[]
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.visualization._target_.endswith("VisualizationBuilder")
        assert isinstance(hydra.utils.instantiate(cfg.visualization), VisualizationBuilder)
    GlobalHydra.instance().clear()


def test_visualization_outputs(tmp_path: Path) -> None:
    """Stage C produces the report, figure and HTML from Stage A + fake embeddings."""
    onto = tmp_path / "onto"
    OntologyBuilder(
        source_path=str(FIXTURE), output_dir=str(onto), version="test", namespace=CGO_NS
    ).build()

    registry = pd.read_parquet(onto / "entities.parquet")
    iris = registry["iri"].tolist()
    emb_dir = tmp_path / "emb" / "rdf2vec" / "test"
    emb_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.save(emb_dir / "vectors.npy", rng.standard_normal((len(iris), 8)).astype(np.float32))
    (emb_dir / "entities.json").write_text(json.dumps(iris), encoding="utf-8")

    out = tmp_path / "viz"
    report = VisualizationBuilder(
        embeddings_dir=str(tmp_path / "emb"),
        ontology_dir=str(onto),
        output_dir=str(out),
        version="test",
        namespace=CGO_NS,
        methods=["rdf2vec"],
        perplexity=3,
    ).run()

    assert (out / "compare_2d.png").is_file()
    assert (out / "cgo2vec_embeddings.html").is_file()
    assert (out / "comparison_report.json").is_file()
    assert "rdf2vec" in report["methods"]
    assert report["methods"]["rdf2vec"]["structure_test"]["n_linked_pairs"] == 4
