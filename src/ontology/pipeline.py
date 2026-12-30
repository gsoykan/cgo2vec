"""Stage A runner — orchestrates load -> extract -> write for CGO.

Instantiated by Hydra from ``configs/ontology/cgo.yaml`` (``_target_``) and
driven by ``src/build_ontology.py``.
"""

from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.ontology.artifacts import write_artifacts
from src.ontology.extract import (
    build_entity_registry,
    build_hierarchy_edges,
    build_stats,
    build_triples,
)
from src.ontology.loader import load_graph
from src.utils.provenance import build_provenance
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Packages whose versions are recorded in the provenance for reproducibility.
_TOOL_PACKAGES = ["rdflib", "owlready2", "owlrl", "pandas", "pyarrow"]


class OntologyBuilder:
    """Parse CGO and emit the canonical knowledge-graph artifact set."""

    def __init__(
        self,
        source_path: str,
        output_dir: str,
        version: str,
        namespace: str,
        materialize_inference: bool = False,
        relation_map: dict[str, str] | DictConfig | None = None,
        hierarchy_relations: list[str] | None = None,
    ) -> None:
        """See ``configs/ontology/cgo.yaml`` for the meaning of each field."""
        self.source_path = source_path
        self.output_dir = output_dir
        self.version = version
        self.namespace = namespace
        self.materialize_inference = materialize_inference
        self.relation_map = (
            dict(OmegaConf.to_container(relation_map, resolve=True))
            if OmegaConf.is_config(relation_map)
            else dict(relation_map or {})
        )
        self.hierarchy_relations = list(hierarchy_relations or ["subClassOf", "partOf", "hasPart"])

    def build(self, seed: int = 42, cfg: DictConfig | None = None) -> dict[str, Any]:
        """Run the full Stage-A pipeline and write artifacts.

        :param seed: Seed recorded in the provenance (parity with other stages).
        :param cfg: Full run config for the provenance snapshot; falls back to
            this builder's own parameters when not supplied.
        :return: The computed ``stats`` dict.
        """
        graph = load_graph(self.source_path, materialize_inference=self.materialize_inference)

        registry = build_entity_registry(graph, self.namespace)
        triples, relations = build_triples(
            graph, registry, relation_map=self.relation_map, namespace=self.namespace
        )
        hierarchy = build_hierarchy_edges(triples, self.hierarchy_relations)
        stats = build_stats(graph, registry, triples, hierarchy, self.namespace)
        log.info(f"Extracted stats: {stats['registry']} | {stats['artifacts']}")

        snapshot = cfg if cfg is not None else OmegaConf.create(self._params())
        provenance = build_provenance(
            self.source_path,
            snapshot,
            seed,
            tool_packages=_TOOL_PACKAGES,
            extra={"stage": "ontology", "version": self.version, "stats": stats},
        )

        write_artifacts(
            self.output_dir,
            {
                "entities": registry,
                "triples": triples,
                "hierarchy_edges": hierarchy,
                "relations": relations,
                "stats": stats,
            },
            provenance,
        )
        return stats

    def _params(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "output_dir": self.output_dir,
            "version": self.version,
            "namespace": self.namespace,
            "materialize_inference": self.materialize_inference,
            "relation_map": self.relation_map,
            "hierarchy_relations": self.hierarchy_relations,
        }
