"""Read GreenLight world-sim CSVs into compact float32 arrays.

The CSVs written by Stage D have a **three-row header** — names, then units, then
descriptions — and the first column name carries a UTF-8 BOM. Only the requested
channels are parsed (``usecols``), which is the main cost saving: a world-sim file has
351 columns and the base channel sets need ~23, so the parse touches a fraction of
the bytes.

The output is one ``(T, N)`` float32 array per file plus the time axis; nothing is
cached on disk, so there is no cache to invalidate.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Header rows below the column names: row 1 is units, row 2 is descriptions.
_HEADER_SKIPROWS = [1, 2]

# The time column, in seconds since the start of the simulation.
TIME_COLUMN = "Time"


@dataclass
class Series:
    """One loaded simulation run."""

    name: str
    values: np.ndarray  # (T, N) float32, physical units
    time_s: np.ndarray  # (T,) float64 seconds since series start
    dt_seconds: float
    start_date: pd.Timestamp | None = None  # wall-clock time of time_s == 0

    def __len__(self) -> int:
        """Number of timesteps."""
        return int(self.values.shape[0])

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        """Absolute timestamp per step.

        :raises ValueError: If the series has no start date.
        """
        if self.start_date is None:
            raise ValueError(
                f"{self.name}: no start_date, so absolute timestamps are unknown. "
                "Set `start_date` on the datamodule, or keep the Stage D artifacts "
                "(provenance.json, or the *_simulation_log.txt) beside the CSV."
            )
        return pd.to_datetime(self.start_date) + pd.to_timedelta(self.time_s, unit="s")


# The formatted weather file GreenLight loads is named
# `weather_<loc>_from_<mon>_<dd>_<hhmmss>.csv`, which pins the season start except
# for the year.
_WEATHER_NAME = re.compile(
    r"weather_[a-z]+_from_(?P<mon>[a-z]{3})_(?P<day>\d{2})_(?P<hh>\d{2})(?P<mm>\d{2})(?P<ss>\d{2})"
)


def discover_start_date(csv_path: str | Path) -> pd.Timestamp | None:
    """Find a series' start date from the artifacts Stage D writes beside it.

    Two sources, in order of authority:

    1. ``provenance.json`` — Stage D records ``start_date`` there verbatim, so it
       cannot drift from the data the way a duplicated config value would.
    2. the simulation log — it names the formatted weather file, whose name encodes
       the month, day and time of the season start. The year is not in the name, so
       :data:`~src.simdata.pipeline.REFERENCE_YEAR` supplies it; that is the same
       constant Stage D used to build the date, so it is a shared assumption rather
       than a guess. This recovers the date for runs whose provenance was not kept.

    :param csv_path: Path to a simulation CSV.
    :return: The start date, or ``None`` if neither source yields one.
    """
    path = Path(csv_path)

    provenance = path.parent / "provenance.json"
    if provenance.is_file():
        try:
            recorded = json.loads(provenance.read_text(encoding="utf-8")).get("start_date")
        except (OSError, ValueError):
            recorded = None
        if recorded:
            log.info(f"  {path.name}: start date {recorded} (from provenance.json)")
            return pd.Timestamp(recorded)

    return _start_date_from_log(path)


def _start_date_from_log(csv_path: Path) -> pd.Timestamp | None:
    """Recover the start date from the weather file named in the simulation log."""
    sim_log = csv_path.with_name(f"{csv_path.stem}_simulation_log.txt")
    if not sim_log.is_file():
        return None
    try:
        match = _WEATHER_NAME.search(sim_log.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None
    if match is None:
        return None

    from src.simdata.pipeline import REFERENCE_YEAR

    try:
        stamp = pd.Timestamp(
            f"{REFERENCE_YEAR}-{match['mon']}-{match['day']} "
            f"{match['hh']}:{match['mm']}:{match['ss']}"
        )
    except ValueError:
        return None
    log.info(
        f"  {csv_path.name}: start date {stamp.isoformat()} "
        f"(from the simulation log; year {REFERENCE_YEAR} assumed, no provenance.json)"
    )
    return stamp


def load_series(
    csv_path: str | Path,
    channels: tuple[str, ...],
    time_step_minutes: int | None = None,
    start_date: str | pd.Timestamp | None = None,
) -> Series:
    """Load one world-sim CSV, keeping only ``channels``.

    :param csv_path: Path to a ``<loc>_<lamp>_<scenario>.csv`` from Stage D.
    :param channels: Ordered channel names to keep; becomes the ``N`` axis.
    :param time_step_minutes: Optional mean-resample interval. Averaging preserves
        flux integrals, so it is preferred over plain subsampling.
    :param start_date: Wall-clock time of ``Time == 0``. Falls back to
        :func:`discover_start_date`, which reads the Stage D artifacts beside the CSV.
    :return: The loaded :class:`Series`.
    :raises FileNotFoundError: If the CSV is absent.
    :raises ValueError: If a requested channel is not a column in the CSV.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Simulation CSV not found: {path}")

    available = _columns(path)
    missing = [c for c in channels if c not in available]
    if missing:
        raise ValueError(
            f"{path.name}: requested channel(s) not present: {missing}\n"
            "Check the channel set against the CSV header (see src/data/channels.py)."
        )

    frame = pd.read_csv(
        path,
        usecols=[TIME_COLUMN, *channels],
        skiprows=_HEADER_SKIPROWS,
        encoding="utf-8-sig",
    )

    time_s = frame[TIME_COLUMN].to_numpy(dtype=np.float64)
    # Reorder to the canonical channel order; usecols does not preserve the request order.
    values = frame[list(channels)].to_numpy(dtype=np.float32)

    if time_step_minutes is not None:
        values, time_s = _resample(values, time_s, time_step_minutes * 60)

    dt = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.0
    resolved = pd.Timestamp(start_date) if start_date is not None else discover_start_date(path)
    log.info(
        f"  Loaded {path.name}: {values.shape[0]} steps x {values.shape[1]} channels, dt={dt:.0f}s"
    )
    return Series(name=path.stem, values=values, time_s=time_s, dt_seconds=dt, start_date=resolved)


def _columns(path: Path) -> list[str]:
    """Return the CSV's column names (first header row only)."""
    head = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    return list(head.columns)


def _resample(
    values: np.ndarray, time_s: np.ndarray, step_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-aggregate a series onto a coarser regular grid.

    :param values: ``(T, N)`` array.
    :param time_s: ``(T,)`` seconds.
    :param step_s: Target interval in seconds.
    :return: The resampled ``(values, time_s)``.
    """
    native = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.0
    if native <= 0 or step_s <= native:
        return values, time_s

    factor = round(step_s / native)
    if factor <= 1:
        return values, time_s

    usable = (values.shape[0] // factor) * factor
    blocks = values[:usable].reshape(-1, factor, values.shape[1])
    return blocks.mean(axis=1).astype(np.float32), time_s[:usable:factor]


def time_features(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Cyclic calendar features for each timestep.

    Time-of-day and day-of-year are encoded as sine/cosine pairs. The cyclic form
    has no discontinuity at midnight or New Year, unlike a linear encoding where
    23:59 and 00:01 sit at opposite ends of the range.

    The features are **absolute calendar values**, derived from real timestamps
    rather than from elapsed time: a season starting on 26 September must land at
    the calendar phase of late September, not at phase zero, or the seasonal signal
    is shifted with respect to the weather driving it. The year length follows each
    timestamp's own year, so leap years do not skew the phase.

    :param timestamps: Absolute timestamp per step.
    :return: ``(T, 4)`` float32 array ``[sin_day, cos_day, sin_year, cos_year]``.
    """
    stamps = pd.DatetimeIndex(timestamps)

    seconds_into_day = (
        stamps.hour * 3600 + stamps.minute * 60 + stamps.second + stamps.microsecond / 1e6
    )
    tod = 2.0 * np.pi * np.asarray(seconds_into_day, dtype=np.float64) / 86400.0

    year_length = np.where(stamps.is_leap_year, 366.0, 365.0)
    doy = 2.0 * np.pi * (np.asarray(stamps.dayofyear, dtype=np.float64) - 1.0) / year_length

    return np.stack([np.sin(tod), np.cos(tod), np.sin(doy), np.cos(doy)], axis=1).astype(
        np.float32
    )


N_TIME_FEATURES = 4
