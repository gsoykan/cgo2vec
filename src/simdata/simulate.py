"""The scenario payload and the (parallel) GreenLight simulation runners.

``greenlight`` is imported lazily via :func:`require_greenlight` so importing this
module never requires the simulator stack. Simulations run in a process pool, with
worker logs funnelled back through a queue.
"""

import concurrent.futures
import logging
import logging.handlers
import multiprocessing
import os
import sys
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from src.simdata.locations import LOCATIONS
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Model definitions, relative to the installed package's models directory.
GL_MODEL = os.path.join("katzin_2021", "definition", "main_katzin_2021.json")
GL_HPS_LAMP = os.path.join("katzin_2021", "definition", "lamp_hps_katzin_2021.json")


def require_greenlight() -> Any:
    """Import and return the ``greenlight`` module, or exit with install help."""
    try:
        import greenlight
    except ImportError:
        sys.exit(
            "The 'greenlight' package is not installed.\n"
            "  Install it with:  uv sync --extra simdata\n"
            "  Or, for local simulator development:  uv pip install -e ../GreenLight-v2"
        )
    return greenlight


def gl_models_path() -> str:
    """Return the models directory inside the installed ``greenlight`` package."""
    require_greenlight()
    return str(resources.files("greenlight") / "models")


@dataclass
class Scenario:
    """One simulation scenario: a set of parameter overrides over the base model."""

    label: str
    locations: list[str]
    param_overrides: dict[str, str] = field(default_factory=dict)
    # Used when HPS and LED need different values for the same parameter.
    param_overrides_hps: dict[str, str] | None = None
    param_overrides_led: dict[str, str] | None = None
    lamp_types: list[str] = field(default_factory=lambda: ["hps", "led"])

    def overrides_for(self, lamp_type: str) -> dict[str, str]:
        """Return the parameter overrides that apply to one lamp type.

        A lamp-specific override set wins over the shared one when present.

        :param lamp_type: Either ``"hps"`` or ``"led"``.
        :return: The parameter overrides for that lamp type.
        """
        if lamp_type == "hps" and self.param_overrides_hps is not None:
            return self.param_overrides_hps
        if lamp_type == "led" and self.param_overrides_led is not None:
            return self.param_overrides_led
        return self.param_overrides

    def jobs(self) -> list[tuple[str, str]]:
        """Return every ``(location, lamp_type)`` pair this scenario simulates."""
        return [(loc, lamp) for loc in self.locations for lamp in self.lamp_types]


def build_param_mods(params: dict[str, str]) -> list[dict]:
    """Convert a flat ``{param: value}`` dict into GreenLight's mods format.

    :param params: Parameter overrides.
    :return: One single-key mod dict per parameter (empty list if no overrides).
    """
    return [{name: {"definition": val}} for name, val in params.items()]


def _worker_logging_init(queue: multiprocessing.Queue) -> None:
    """Route all worker-process log records through the shared queue."""
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(logging.handlers.QueueHandler(queue))
    root.setLevel(logging.INFO)


def run_single_simulation(
    location_key: str,
    lamp_type: str,
    scenario: Scenario,
    weather_file: str,
    season_length_days: int,
    output_step: int,
    output_dir: str | Path,
    skip_existing: bool = False,
) -> Path:
    """Run one GreenLight simulation and return its output CSV path.

    :param location_key: Short location code, e.g. ``"ams"``.
    :param lamp_type: Either ``"hps"`` or ``"led"``.
    :param scenario: The scenario being simulated.
    :param weather_file: Formatted weather CSV for this location.
    :param season_length_days: Season length in days.
    :param output_step: Output resolution in seconds.
    :param output_dir: Scenario output directory.
    :param skip_existing: Return early if the output CSV already exists.
    :return: Path to the simulation output CSV.
    """
    greenlight = require_greenlight()

    output_filename = f"{location_key}_{lamp_type}_{scenario.label}.csv"
    full_output = Path(output_dir) / output_filename
    full_output.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and full_output.is_file():
        log.info(f"  SKIP (exists): {output_filename}")
        return full_output

    options = {
        "options": {
            "t_end": str(season_length_days * 24 * 3600),
            "output_step": str(output_step),
        }
    }

    input_parts: list = [GL_MODEL, options]
    if lamp_type == "hps":  # LED is the default lamp in katzin_2021
        input_parts.append(GL_HPS_LAMP)
    input_parts.extend(build_param_mods(scenario.overrides_for(lamp_type)))
    input_parts.append(weather_file)

    # output_path must be absolute: a relative path is resolved against base_path,
    # which lives inside the installed greenlight package.
    mdl = greenlight.GreenLight(
        base_path=gl_models_path(),
        input_prompt=input_parts,
        output_path=str(full_output),
    )
    mdl.run()

    return full_output


def run_scenario(
    scenario: Scenario,
    weather_paths: dict[str, str],
    season_length_days: int,
    output_step: int,
    output_dir: str | Path,
    skip_existing: bool = False,
    workers: int = 1,
) -> list[dict]:
    """Run every ``(location, lamp)`` simulation for one scenario.

    :param scenario: The scenario to simulate.
    :param weather_paths: Formatted weather CSV per location code.
    :param season_length_days: Season length in days.
    :param output_step: Output resolution in seconds.
    :param output_dir: Scenario output directory.
    :param skip_existing: Skip simulations whose output CSV already exists.
    :param workers: Number of parallel worker processes.
    :return: One metadata dict per simulation.
    """
    results: list[dict] = []
    jobs = scenario.jobs()
    total = len(jobs)
    log.info(f"  Submitting {total} simulations with {workers} worker(s)...")

    log_queue: multiprocessing.Queue = multiprocessing.Queue()
    listener = logging.handlers.QueueListener(
        log_queue, *logging.getLogger().handlers, respect_handler_level=True
    )
    listener.start()

    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_logging_init,
            initargs=(log_queue,),
        ) as executor:
            future_to_job = {
                executor.submit(
                    run_single_simulation,
                    loc_key,
                    lamp_type,
                    scenario,
                    weather_paths[loc_key],
                    season_length_days,
                    output_step,
                    output_dir,
                    skip_existing,
                ): (loc_key, lamp_type)
                for loc_key, lamp_type in jobs
            }

            for done, future in enumerate(concurrent.futures.as_completed(future_to_job), 1):
                loc_key, lamp_type = future_to_job[future]
                label = f"[{done}/{total}] {scenario.label}: {loc_key}_{lamp_type}"
                record = {
                    "scenario": scenario.label,
                    "location": loc_key,
                    "location_name": LOCATIONS[loc_key]["name"],
                    "lamp_type": lamp_type,
                }
                try:
                    output_path = future.result()
                except Exception:
                    log.exception(f"  {label} - FAILED")
                    results.append({**record, "status": "failed"})
                else:
                    log.info(f"  {label} - done")
                    results.append({**record, "output_path": str(output_path), "status": "ok"})
    finally:
        listener.stop()

    return results
