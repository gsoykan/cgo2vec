"""Stage C runner — orchestrates compare -> plot -> HTML artifact.

Instantiated by Hydra from ``configs/visualization/compare.yaml`` and driven by
``src/build_visualization.py``.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import ListConfig, OmegaConf

from src.utils.provenance import build_provenance
from src.utils.pylogger import RankedLogger
from src.visualization import artifact, compare, plot

log = RankedLogger(__name__, rank_zero_only=True)


class VisualizationBuilder:
    """Compare embedding methods and render the 2D map + HTML report."""

    def __init__(
        self,
        embeddings_dir: str,
        ontology_dir: str,
        output_dir: str,
        version: str,
        namespace: str,
        methods: list[str] | ListConfig | None = None,
        queries: list[str] | ListConfig | None = None,
        annotate: list[str] | ListConfig | None = None,
        perplexity: int = 30,
        seed: int = 42,
    ) -> None:
        """See ``configs/visualization/compare.yaml`` for each field."""
        self.embeddings_dir = embeddings_dir
        self.ontology_dir = ontology_dir
        self.output_dir = output_dir
        self.version = version
        self.namespace = namespace
        self.methods = list(methods or ["rdf2vec", "owl2vec"])
        self.queries = list(queries) if queries else compare.DEFAULT_QUERIES
        self.annotate = list(annotate) if annotate else plot.DEFAULT_ANNOTATE
        self.perplexity = perplexity
        self.seed = seed

    def run(self) -> dict[str, Any]:
        """Run the full Stage-C pipeline and write artifacts.

        :return: The comparison report dict.
        """
        registry = pd.read_parquet(Path(self.ontology_dir) / "entities.parquet")
        hierarchy = pd.read_csv(Path(self.ontology_dir) / "hierarchy_edges.tsv", sep="\t")

        loaded = {}
        for method in self.methods:
            model = compare.load_method(self.embeddings_dir, method, self.version)
            if model is None:
                log.warning(f"[visualize] no artifacts for '{method}' — skipping")
                continue
            loaded[method] = model
            log.info(f"[visualize] loaded {method}: {len(model['entities'])} entities")
        if not loaded:
            raise FileNotFoundError(
                f"No embedding artifacts found under {self.embeddings_dir} for {self.methods}. "
                "Run Stage B (src/build_embeddings.py) first."
            )

        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        report = compare.build_report(loaded, hierarchy, registry, self.queries, self.namespace)
        (out / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for method, info in report["methods"].items():
            log.info(f"[visualize] {method} structure test: {info['structure_test']}")

        png = plot.render_tsne(
            loaded,
            registry,
            hierarchy,
            str(out / "compare_2d.png"),
            self.namespace,
            annotate=self.annotate,
            perplexity=self.perplexity,
            seed=self.seed,
        )
        html = artifact.render_html(png, report, str(out / "cgo2vec_embeddings.html"))
        log.info(f"[visualize] wrote {png} and {html}")

        provenance = build_provenance(
            Path(self.ontology_dir) / "entities.parquet",
            OmegaConf.create(self._params()),
            self.seed,
            tool_packages=["scikit-learn", "matplotlib", "pandas", "numpy"],
            extra={"stage": "visualization", "version": self.version, "report": report["methods"]},
        )
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        return report

    def _params(self) -> dict[str, Any]:
        return {
            "embeddings_dir": self.embeddings_dir,
            "ontology_dir": self.ontology_dir,
            "output_dir": self.output_dir,
            "version": self.version,
            "namespace": self.namespace,
            "methods": self.methods,
            "queries": self.queries,
            "annotate": self.annotate,
            "perplexity": self.perplexity,
            "seed": self.seed,
        }
