"""Entry point for Stage C — CGO embedding visualization & comparison.

Mirrors ``src/build_ontology.py``. Reads Stage A + Stage B artifacts and writes
a comparison report, a 2D t-SNE figure, and a self-contained HTML report under
``data/artifacts/visualization/<version>/``.

Run::

    python src/build_visualization.py
    python src/build_visualization.py visualization.methods=[rdf2vec]
"""

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import RankedLogger, extras  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="build_visualization.yaml")
def main(cfg: DictConfig) -> None:
    """Compare embedding methods and render the 2D map + HTML report.

    :param cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    log.info(f"Stage C (visualization) — version={cfg.get('version')}")
    builder = hydra.utils.instantiate(cfg.visualization)
    report = builder.run()
    for method, info in report["methods"].items():
        log.info(f"{method}: {info['structure_test']}")
    log.info(f"Done. Wrote visualization to {cfg.visualization.output_dir}")


if __name__ == "__main__":
    main()
