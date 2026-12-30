"""Entry point for Stage B — CGO embeddings.

Mirrors ``src/build_ontology.py``. Selects an embedding method via the
``embeddings`` config group and runs it in its pinned sidecar virtualenv,
writing vectors + metadata under ``data/artifacts/embeddings/<method>/``.

Run::

    python src/build_embeddings.py                              # default: rdf2vec
    python src/build_embeddings.py embeddings=owl2vec
    python src/build_embeddings.py -m embeddings=rdf2vec,owl2vec  # both (multirun)

Sidecar venvs must exist first — see docs/CGO_PIPELINE.md.
"""

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import RankedLogger, extras  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="build_embeddings.yaml")
def main(cfg: DictConfig) -> None:
    """Run the selected embedding method in its sidecar and validate outputs.

    :param cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    method = cfg.embeddings.get("_target_", "?").rsplit(".", 1)[-1]
    log.info(f"Stage B (embeddings) — {method}, version={cfg.get('version')}")
    runner = hydra.utils.instantiate(cfg.embeddings)
    out = runner.run()
    log.info(f"Done. Embeddings written to {out}")


if __name__ == "__main__":
    main()
