"""EnergyPlus to GreenLight weather conversion, with caching.

GreenLight needs its own weather format, so each location's EnergyPlus CSV is
converted once and cached. Conversions are done sequentially before the parallel
simulation phase, so workers never race on the same output file.
"""

import csv
import datetime as dt
from pathlib import Path

from src.simdata.locations import LOCATIONS, get_weather_csv_path
from src.simdata.simulate import require_greenlight
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Outdoor CO2 assumed by the original world-simulation study.
CO2_OUT_PPM = 410

# The formatted weather CSV starts with three header rows: name, description, unit.
_HEADER_ROWS = 3

# EnergyPlus records are hourly, so the converted file must step by an hour.
_EXPECTED_STEP_S = 3600


def validate_weather_file(path: str | Path, season_length_days: int) -> None:
    """Check that a converted weather file has a sane ``Time`` axis.

    GreenLight builds the ``Time`` column with
    ``df["datetime"].values.astype(float) // 1e09``, which silently assumes pandas
    hands back ``datetime64[ns]``. pandas 3.0 defaults to ``datetime64[us]``, so the
    divisor is 1000x too large and every timestamp collapses (a 1-day file ends at
    ~87 instead of 86400). The weather *values* stay correct, so the only symptom is
    a wrong time axis and therefore a wrong simulation. Fail loudly instead.

    :param path: The converted weather CSV.
    :param season_length_days: Season length the file should cover.
    :raises RuntimeError: If the time axis is not hourly and of the expected span.
    """
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))

    times = [float(r[0]) for r in rows[_HEADER_ROWS:] if r and r[0]]
    if len(times) < 2:
        raise RuntimeError(f"Converted weather file has no data rows: {path}")

    step = times[1] - times[0]
    span_days = (times[-1] - times[0]) / 86400
    if step != _EXPECTED_STEP_S or abs(span_days - season_length_days) > 1:
        raise RuntimeError(
            f"Converted weather file has a corrupt time axis: {path}\n"
            f"  first step {step}s (expected {_EXPECTED_STEP_S}s), "
            f"span {span_days:.2f} days (expected ~{season_length_days})\n"
            "This is the greenlight/pandas datetime-resolution mismatch: "
            "energy_plus.py assumes datetime64[ns] but pandas >=3.0 uses "
            "datetime64[us]. Fix the converter in the GreenLight fork, or install "
            "pandas <3 for data generation. See docs/SIM_DATA.md."
        )


def convert_weather(
    weather_dir: str | Path,
    location_key: str,
    start_date: dt.datetime,
    season_length_days: int,
    cache_dir: str | Path,
) -> str:
    """Convert one location's EnergyPlus CSV to GreenLight's weather format.

    :param weather_dir: Directory holding the per-location weather folders.
    :param location_key: Short location code, e.g. ``"ams"``.
    :param start_date: First timestamp of the simulated season.
    :param season_length_days: Season length in days.
    :param cache_dir: Where the converted file is written.
    :return: Path to the formatted weather CSV.
    """
    greenlight = require_greenlight()

    epw_csv = get_weather_csv_path(weather_dir, location_key)
    if not epw_csv.is_file():
        raise FileNotFoundError(
            f"Weather file not found: {epw_csv}\n"
            "Populate the weather directory first:  uv run python scripts/get_weather.py"
        )

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    formatted = greenlight.convert_energy_plus(
        str(epw_csv),
        str(cache / f"weather_{location_key}.csv"),
        t_out_start=start_date,
        t_out_end=start_date + dt.timedelta(days=season_length_days),
        co2_out_ppm=CO2_OUT_PPM,
        output_format="katzin2021",
    )
    validate_weather_file(formatted, season_length_days)
    return formatted


def resolve_weather_files(
    weather_dir: str | Path,
    location_keys: list[str],
    start_date: dt.datetime,
    season_length_days: int,
    cache_dir: str | Path,
) -> dict[str, str]:
    """Return a formatted weather file per location, converting what is not cached.

    A cached file is only reused if it still validates. The cache name encodes the
    start date but not the season length, so a file left by a shorter run (or by an
    older, buggy converter) would otherwise be reused indefinitely; such a file is
    discarded and regenerated instead.

    :param weather_dir: Directory holding the per-location weather folders.
    :param location_keys: Short location codes to prepare.
    :param start_date: First timestamp of the simulated season.
    :param season_length_days: Season length in days.
    :param cache_dir: Where converted files are cached.
    :return: Mapping of location code to formatted weather CSV path.
    """
    cache = Path(cache_dir)
    paths: dict[str, str] = {}

    for key in location_keys:
        # convert_energy_plus stamps the start date into the name, so match on a glob.
        cached = sorted(cache.glob(f"weather_{key}_from_*.csv"))
        if cached and _reusable(cached[0], season_length_days, key):
            paths[key] = str(cached[0])
            continue
        log.info(f"  Converting weather for {key} ({LOCATIONS[key]['name']})...")
        paths[key] = convert_weather(weather_dir, key, start_date, season_length_days, cache)

    return paths


def _reusable(cached: Path, season_length_days: int, location_key: str) -> bool:
    """Return whether a cached weather file can be reused, deleting it if not."""
    try:
        validate_weather_file(cached, season_length_days)
    except (RuntimeError, OSError, ValueError) as ex:
        # Reason is on the first line; the rest is remediation advice for a live run.
        reason = str(ex).splitlines()[0]
        log.warning(f"  Discarding unusable cached weather for {location_key}: {reason}")
        cached.unlink(missing_ok=True)
        return False
    return True
