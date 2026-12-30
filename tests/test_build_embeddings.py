"""Tests for Stage B — build_embeddings sidecar orchestration.

The real sidecar runs (official pyrdf2vec / owl2vec-star) are exercised only when
their venvs exist and are marked slow; here we unit-test the orchestration logic
(venv resolution, job spec, artifact validation, entity_id join) with a mocked
subprocess so no sidecar is required.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pytest
import rootutils
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from src.embeddings import base
from src.embeddings.rdf2vec import RDF2VecRunner


def _fake_venv(tmp_path: Path) -> Path:
    """Create a sidecar layout with dummy interpreters + worker (never executed)."""
    venv = tmp_path / "envs" / "fake" / ".venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "bin").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").write_text("")
    (venv / "bin" / "python").write_text("")
    (venv.parent / "worker.py").write_text("")
    return venv


def _runner(tmp_path: Path, **overrides) -> RDF2VecRunner:
    kwargs = {
        "sidecar_venv": str(_fake_venv(tmp_path)),
        "ontology_path": "x.ttl",
        "output_dir": str(tmp_path / "out"),
        "version": "v",
        "namespace": "ns#",
        "params": {"vector_size": 3},
    }
    kwargs.update(overrides)
    return RDF2VecRunner(**kwargs)


def test_build_embeddings_config() -> None:
    """The root config composes and instantiates the default RDF2Vec runner."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="build_embeddings.yaml", return_hydra_config=True, overrides=[])
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.embeddings._target_.endswith("RDF2VecRunner")
        assert hydra.utils.instantiate(cfg.embeddings).method == "rdf2vec"
    GlobalHydra.instance().clear()


def test_venv_python_missing(tmp_path: Path) -> None:
    """A missing sidecar venv raises a helpful FileNotFoundError."""
    runner = RDF2VecRunner(
        sidecar_venv=str(tmp_path / "nope" / ".venv"),
        ontology_path="x",
        output_dir=str(tmp_path / "o"),
        version="v",
        namespace="ns",
        params={},
    )
    with pytest.raises(FileNotFoundError):
        runner._venv_python()


def test_venv_python_resolves(tmp_path: Path) -> None:
    """A present venv resolves to its interpreter."""
    runner = _runner(tmp_path)
    assert runner._venv_python().name in ("python.exe", "python", "python3")


def test_run_with_mocked_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run() writes a job, validates the (mocked) output, and joins entity ids."""
    registry = pd.DataFrame({"entity_id": [0, 1], "iri": ["ns#A", "ns#B"]})
    reg_path = tmp_path / "entities.parquet"
    registry.to_parquet(reg_path)
    runner = _runner(tmp_path, namespace="ns#", registry_path=str(reg_path))

    def fake_run(cmd, check=True, env=None):  # signature parity with subprocess.run
        job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text(encoding="utf-8"))
        out = Path(job["output_dir"])
        np.save(out / "vectors.npy", np.ones((2, 3), dtype=np.float32))
        (out / "entities.json").write_text(json.dumps(["ns#A", "ns#B"]), encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({"method": "rdf2vec"}), encoding="utf-8")

    monkeypatch.setattr(base.subprocess, "run", fake_run)
    result = runner.run()

    assert (result / "vectors.npy").is_file()
    assert (result / "job.json").is_file()
    assert json.loads((result / "entity_ids.json").read_text(encoding="utf-8")) == [0, 1]


def test_validate_rejects_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A row/entity count mismatch is caught by validation."""
    runner = _runner(tmp_path)

    def fake_run(cmd, check=True, env=None):
        job = json.loads(Path(cmd[cmd.index("--job") + 1]).read_text(encoding="utf-8"))
        out = Path(job["output_dir"])
        np.save(out / "vectors.npy", np.ones((3, 3), dtype=np.float32))  # 3 rows...
        (out / "entities.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")  # ...2 ents
        (out / "meta.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(base.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="row/entity mismatch"):
        runner.run()
