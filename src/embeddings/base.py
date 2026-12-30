"""Shared sidecar-subprocess orchestration for the embedding stage.

A :class:`SidecarRunner` hands a small ``job.json`` to a worker script running
in a pinned sidecar virtualenv, then validates the artifacts the worker writes
back. The official embedding libraries live only in those sidecars — this module
imports numpy/pandas (main env) but never ``pyrdf2vec`` / ``owl2vec-star``.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, ListConfig, OmegaConf

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class SidecarRunner:
    """Run one embedding method in its sidecar venv and collect the output."""

    method = "base"

    def __init__(
        self,
        sidecar_venv: str,
        ontology_path: str,
        output_dir: str,
        version: str,
        namespace: str,
        params: dict[str, Any] | DictConfig,
        registry_path: str | None = None,
        seed_entities: list[str] | None = None,
        imports: list[str] | ListConfig | None = None,
        cache_dir: str | None = None,
    ) -> None:
        """See ``configs/embeddings/*.yaml`` for the meaning of each field."""
        self.sidecar_venv = Path(sidecar_venv)
        self.worker = self.sidecar_venv.parent / "worker.py"
        self.ontology_path = ontology_path
        self.output_dir = output_dir
        self.version = version
        self.namespace = namespace
        self.params = (
            dict(OmegaConf.to_container(params, resolve=True))
            if OmegaConf.is_config(params)
            else dict(params or {})
        )
        self.registry_path = registry_path
        self.seed_entities = seed_entities
        self.imports = list(imports) if imports else []
        self.cache_dir = Path(cache_dir) if cache_dir else Path(self.output_dir) / "_cache"

    # -- venv resolution ---------------------------------------------------
    def _venv_python(self) -> Path:
        """Resolve the sidecar interpreter cross-platform, or raise a hint."""
        for rel in ("Scripts/python.exe", "bin/python", "bin/python3"):
            candidate = self.sidecar_venv / rel
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Sidecar venv not found at {self.sidecar_venv}. "
            f"Set it up first — see envs/{self.sidecar_venv.parent.name}/README.md "
            f"(or docs/CGO_PIPELINE.md)."
        )

    # -- optional input preparation hook -----------------------------------
    def _prepare(self) -> str:
        """Merge the configured ``owl:imports`` into the graph the worker walks.

        CGO declares seven imports but nothing resolves them, so terms like
        ``sosa:ObservableProperty`` reach the walker as bare IRIs with no
        definition: 81 of the 105 externally referenced IRIs are dead ends, and a
        walk that arrives at one simply stops. Merging the imported files gives
        those terms their own structure, which is what lets sibling concepts
        separate — ``cgo:Temperature`` is a subclass of both
        ``sosa:ObservableProperty`` and ``sosa:ActuatableProperty``, but the second
        edge led nowhere until the latter had a definition.

        Only the *walk substrate* changes. Seeds and the registry stay CGO-only, so
        the embedded entity set and its ``entity_id`` axis are untouched.

        :return: Path to the merged graph, or the original when no imports are set.
        """
        if not self.imports:
            return self.ontology_path

        import rdflib
        from rdflib.util import guess_format

        graph = rdflib.Graph()
        graph.parse(Path(self.ontology_path).as_posix(), format="turtle")
        base = len(graph)

        for source in self.imports:
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(
                    f"[{self.method}] import not found: {path}\n"
                    "Fetch the declared imports first:  uv run python scripts/get_cgo.py"
                )
            before = len(graph)
            graph.parse(path.as_posix(), format=guess_format(path.name) or "xml")
            log.info(f"[{self.method}]   +{len(graph) - before:6d} triples from {path.name}")

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        merged = self.cache_dir / "cgo-with-imports.ttl"
        graph.serialize(destination=merged.as_posix(), format="turtle")
        log.info(
            f"[{self.method}] merged {len(self.imports)} import(s): "
            f"{base} -> {len(graph)} triples -> {merged}"
        )
        return merged.as_posix()

    # -- main entry point --------------------------------------------------
    def run(self) -> Path:
        """Execute the sidecar worker and validate its artifacts.

        :return: The output directory containing the embedding artifacts.
        """
        python = self._venv_python()
        onto = self._prepare()
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        job = {
            "method": self.method,
            "ontology_path": str(onto),
            "namespace": self.namespace,
            "seed_entities": self.seed_entities,
            "output_dir": str(out),
            "params": self.params,
        }
        job_path = out / "job.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        cmd = [str(python), str(self.worker), "--job", str(job_path)]
        log.info(f"[{self.method}] launching sidecar:\n  {' '.join(cmd)}")
        # PYTHONNOUSERSITE=1 defeats user-site shadowing.
        env = {**os.environ, "PYTHONNOUSERSITE": "1"}
        subprocess.run(cmd, check=True, env=env)  # noqa: S603 - args are code-controlled

        self._validate(out)
        self._attach_entity_ids(out)
        return out

    # -- post-run validation ----------------------------------------------
    def _validate(self, out: Path) -> None:
        """Sanity-check the worker's artifacts (shape, alignment, finiteness)."""
        vectors = np.load(out / "vectors.npy")
        entities = json.loads((out / "entities.json").read_text(encoding="utf-8"))
        if vectors.ndim != 2:
            raise ValueError(f"[{self.method}] vectors.npy must be 2D, got {vectors.shape}")
        if vectors.shape[0] != len(entities):
            raise ValueError(
                f"[{self.method}] row/entity mismatch: {vectors.shape[0]} vs {len(entities)}"
            )
        if not np.isfinite(vectors).all():
            raise ValueError(f"[{self.method}] vectors.npy contains non-finite values")
        log.info(f"[{self.method}] validated {vectors.shape} for {len(entities)} entities")

    def _attach_entity_ids(self, out: Path) -> None:
        """Join produced IRIs to Stage A's canonical ``entity_id`` (best effort)."""
        if not self.registry_path or not Path(self.registry_path).is_file():
            log.warning(f"[{self.method}] registry not found; skipping entity_id join")
            return
        import pandas as pd

        registry = pd.read_parquet(self.registry_path)
        id_of = dict(zip(registry["iri"], registry["entity_id"], strict=False))
        entities = json.loads((out / "entities.json").read_text(encoding="utf-8"))
        ids = [int(id_of[e]) if e in id_of else -1 for e in entities]
        (out / "entity_ids.json").write_text(json.dumps(ids), encoding="utf-8")
        missing = sum(1 for i in ids if i == -1)
        log.info(f"[{self.method}] attached entity_id ({missing}/{len(ids)} not in registry)")
