"""Entry point for Stage D — GreenLight simulation data.

Mirrors ``src/build_embeddings.py``. Selects a simulation scenario via the
``simdata`` config group and generates its season-long GreenLight runs under
``data/world-sim/<scenario>/``.

Run::

    python src/build_simdata.py                                  # default: reference
    python src/build_simdata.py simdata=colder
    python src/build_simdata.py -m simdata=reference,colder       # both (multirun)
    python src/build_simdata.py simdata.output_step=300 simdata.workers=8

Needs the simulator (``uv sync --extra simdata``) and the weather inputs
(``uv run python scripts/get_weather.py``) — see docs/SIM_DATA.md.
"""

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import RankedLogger, extras  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="build_simdata.yaml")
def main(cfg: DictConfig) -> None:
    """Generate the selected scenario's simulations and write a provenance record.

    :param cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    log.info(f"Stage D (simdata) — {cfg.simdata.get('label', '?')}, version={cfg.get('version')}")
    builder = hydra.utils.instantiate(cfg.simdata)
    results = builder.run(seed=cfg.seed, cfg=cfg)

    ok = sum(1 for r in results if r["status"] == "ok")
    log.info(f"Done. {ok}/{len(results)} simulations written to {builder.scenario_dir}")


if __name__ == "__main__":
    main()
