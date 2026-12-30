"""Entry point for Stage A — CGO ontology processing.

Mirrors ``src/train.py`` so every pipeline stage follows the same shape.

Run (composes the config and prints it; parsing logic not implemented yet)::

    python src/build_ontology.py                      # uses configs/build_ontology.yaml
    python src/build_ontology.py ontology=cgo         # select the ontology config group
    python src/build_ontology.py materialize_inference=true

Loads the CGO source, extracts the canonical knowledge-graph artifacts, and
writes them (plus a provenance record) under ``data/artifacts/ontology/``.
See :mod:`src.ontology` for the full artifact contract.
"""

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# see src/train.py for what setup_root does (PYTHONPATH, PROJECT_ROOT, .env)

from src.utils import RankedLogger, extras  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="build_ontology.yaml")
def main(cfg: DictConfig) -> None:
    """Build the CGO ontology artifact set.

    Instantiates the :class:`~src.ontology.pipeline.OntologyBuilder` from the
    ``ontology`` config group and runs load -> extract -> write, emitting the
    artifact set + provenance record under ``cfg.ontology.output_dir``.

    :param cfg: A DictConfig configuration composed by Hydra.
    """
    # apply extra utilities (print resolved config tree, etc.)
    extras(cfg)

    log.info(f"Stage A (ontology processing) — version={cfg.get('version')}")
    builder = hydra.utils.instantiate(cfg.ontology)
    stats = builder.build(seed=cfg.seed, cfg=cfg)
    log.info(f"Done. Wrote artifacts to {cfg.ontology.output_dir}")
    log.info(f"Stats: {stats['registry']} | {stats['artifacts']}")


if __name__ == "__main__":
    main()
