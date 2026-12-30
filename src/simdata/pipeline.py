"""Stage D runner — orchestrates weather -> simulate -> provenance.

Instantiated by Hydra from ``configs/simdata/*.yaml`` (``_target_``) and driven by
``src/build_simdata.py``.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.simdata.locations import ALL_LOCATIONS
from src.simdata.simulate import GL_MODEL, Scenario, gl_models_path, run_scenario
from src.simdata.weather import resolve_weather_files
from src.utils.provenance import build_provenance
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Packages whose versions are recorded in the provenance for reproducibility.
_TOOL_PACKAGES = ["greenlight", "numpy", "scipy", "pandas"]

# Day-of-year is 1-indexed against this fixed reference year. 2020 is a leap year,
# so the default first_day of 270 resolves to 26 September.
REFERENCE_YEAR = 2020


def _as_dict(value: dict[str, str] | DictConfig | None) -> dict[str, str]:
    """Return a plain dict, resolving a DictConfig if needed."""
    if OmegaConf.is_config(value):
        return dict(OmegaConf.to_container(value, resolve=True))  # type: ignore[arg-type]
    return dict(value or {})


class SimDataBuilder:
    """Generate one scenario's GreenLight simulations and record provenance."""

    def __init__(
        self,
        label: str,
        weather_dir: str,
        output_dir: str,
        version: str,
        locations: list[str] | None = None,
        lamp_types: list[str] | None = None,
        param_overrides: dict[str, str] | DictConfig | None = None,
        param_overrides_hps: dict[str, str] | DictConfig | None = None,
        param_overrides_led: dict[str, str] | DictConfig | None = None,
        first_day: int = 270,
        season_length: int = 350,
        output_step: int = 3600,
        workers: int = 1,
        skip_existing: bool = False,
    ) -> None:
        """See ``configs/simdata/*.yaml`` for the meaning of each field."""
        self.label = label
        self.weather_dir = weather_dir
        self.output_dir = output_dir
        self.version = version
        # locations=null means "all 15"; lamp_types=null means "both".
        self.locations = list(locations) if locations else list(ALL_LOCATIONS)
        self.lamp_types = list(lamp_types) if lamp_types else ["hps", "led"]
        self.param_overrides = _as_dict(param_overrides)
        # Lamp-specific overrides stay None when unset, so they do not mask the shared set.
        self.param_overrides_hps = _as_dict(param_overrides_hps) if param_overrides_hps else None
        self.param_overrides_led = _as_dict(param_overrides_led) if param_overrides_led else None
        self.first_day = first_day
        self.season_length = season_length
        self.output_step = output_step
        self.workers = workers
        self.skip_existing = skip_existing

    @property
    def start_date(self) -> dt.datetime:
        """First timestamp of the simulated season, from ``first_day``."""
        return dt.datetime(year=REFERENCE_YEAR, month=1, day=1) + dt.timedelta(
            days=self.first_day - 1
        )

    @property
    def scenario_dir(self) -> Path:
        """Output directory for this scenario's artifacts."""
        return Path(self.output_dir) / self.label

    def scenario(self) -> Scenario:
        """Build the picklable scenario payload handed to the simulation workers."""
        return Scenario(
            label=self.label,
            locations=self.locations,
            param_overrides=self.param_overrides,
            param_overrides_hps=self.param_overrides_hps,
            param_overrides_led=self.param_overrides_led,
            lamp_types=self.lamp_types,
        )

    def run(self, seed: int = 42, cfg: DictConfig | None = None) -> list[dict]:
        """Run the full Stage-D pipeline for this scenario and write provenance.

        :param seed: Seed recorded in the provenance (the solver is deterministic).
        :param cfg: Full run config for the provenance snapshot; falls back to this
            builder's own parameters when not supplied.
        :return: One metadata dict per simulation.
        """
        weather = Path(self.weather_dir)
        if not weather.is_dir():
            raise FileNotFoundError(
                f"Weather directory not found: {weather}\n"
                "Populate it first:  uv run python scripts/get_weather.py"
            )

        scenario = self.scenario()
        out = self.scenario_dir
        out.mkdir(parents=True, exist_ok=True)

        log.info(
            f"Scenario '{self.label}': {len(scenario.jobs())} simulations "
            f"({len(self.locations)} locations x {len(self.lamp_types)} lamp types), "
            f"{self.season_length}-day season from {self.start_date.strftime('%d %b')}, "
            f"{self.output_step}s output step"
        )

        weather_paths = resolve_weather_files(
            weather,
            self.locations,
            self.start_date,
            self.season_length,
            Path(self.output_dir) / "_weather_cache",
        )

        results = run_scenario(
            scenario=scenario,
            weather_paths=weather_paths,
            season_length_days=self.season_length,
            output_step=self.output_step,
            output_dir=out,
            skip_existing=self.skip_existing,
            workers=self.workers,
        )

        snapshot = cfg if cfg is not None else OmegaConf.create(self._params())
        provenance = build_provenance(
            Path(gl_models_path()) / GL_MODEL,
            snapshot,
            seed,
            tool_packages=_TOOL_PACKAGES,
            extra={
                "stage": "simdata",
                "version": self.version,
                "model": "katzin_2021",
                "scenario": self.label,
                "start_date": self.start_date.isoformat(),
                "results": results,
            },
        )
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

        ok = sum(1 for r in results if r["status"] == "ok")
        failed = [r for r in results if r["status"] == "failed"]
        log.info(f"Wrote {ok} simulations to {out} ({len(failed)} failed)")
        for r in failed:
            log.warning(f"  failed: {r['scenario']}/{r['location']}_{r['lamp_type']}")

        return results

    def _params(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "weather_dir": self.weather_dir,
            "output_dir": self.output_dir,
            "version": self.version,
            "locations": self.locations,
            "lamp_types": self.lamp_types,
            "param_overrides": self.param_overrides,
            "param_overrides_hps": self.param_overrides_hps,
            "param_overrides_led": self.param_overrides_led,
            "first_day": self.first_day,
            "season_length": self.season_length,
            "output_step": self.output_step,
            "workers": self.workers,
            "skip_existing": self.skip_existing,
        }
