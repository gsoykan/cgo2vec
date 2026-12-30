"""Validate GreenLight simulation CSVs (and converted weather files) for frozen weather.

The released ``ams_hps_referenceSetting.csv`` was generated against a stale 3-day
weather cache: the generation script's ``--test`` mode left a 3-day converted weather
file behind, the full run reused it (the cache name encodes the start date but not the
season length), and GreenLight holds the last table value beyond the end of the input
table. Result: every outdoor driver frozen at its day-3 value for the remaining 347
days, while the indoor states keep evolving — easy to miss unless you plot the weather.

This script catches that failure class: for each continuous-valued weather column it
finds the longest run of identical consecutive values and fails the file when a run
exceeds a threshold (default 1 day). ``tOut``, ``vpOut`` and ``tSky`` are the deciding
columns; real hourly weather never repeats these floats for a day. ``iGlob``, ``wind``
and the day/night switches are reported but never fail a file: polar-winter nights make
long constant stretches of those legitimate (Kiruna's sun does not rise for weeks).

It also checks the ``Time`` axis (monotonic, uniform step) — the symptom of the
pandas>=3 ``datetime64[us]`` converter bug documented in docs/SIM_DATA.md — and,
optionally, that the file spans an expected number of days (``--expect-days``).

Deliberately stdlib-only, so it runs anywhere the data lives (e.g. on the cluster)
with a bare ``python3``.

Run::

    uv run python scripts/validate_simdata.py                       # data/world-sim
    python3 scripts/validate_simdata.py /path/to/referenceSetting   # a directory
    python3 scripts/validate_simdata.py ams_hps_referenceSetting.csv --expect-days 350

Exit code 0 when every file passes, 1 otherwise.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = REPO_ROOT / "data" / "world-sim"

# The formatted CSVs start with three header rows: name, description, unit.
HEADER_ROWS = 3

# Continuous-valued outdoor drivers: a day-long run of identical values in any of
# these is physically implausible and fails the file.
DECIDING_COLUMNS = ["tOut", "vpOut", "tSky"]

# Reported for context but never decisive: legitimately constant for long stretches
# (nights, polar winters, calm spells, quantised sensor steps).
INFO_COLUMNS = ["iGlob", "wind", "co2Out", "isDay"]


@dataclass
class RunTracker:
    """Longest run of identical consecutive values in one column, streamed."""

    current_value: float | None = None
    current_start: int = 0
    current_length: int = 0
    best_value: float | None = None
    best_start: int = 0
    best_length: int = 0

    def feed(self, index: int, value: float) -> None:
        if value == self.current_value:
            self.current_length += 1
        else:
            self.current_value = value
            self.current_start = index
            self.current_length = 1
        if self.current_length > self.best_length:
            self.best_value = self.current_value
            self.best_length = self.current_length
            self.best_start = self.current_start


@dataclass
class FileReport:
    """Validation outcome for one CSV."""

    path: Path
    ok: bool
    lines: list[str]


def validate_file(path: Path, max_const_days: float, expect_days: float | None) -> FileReport:
    """Validate one simulation or weather CSV.

    :param path: The CSV to check.
    :param max_const_days: Longest tolerated run of identical values in a deciding
        column, in days.
    :param expect_days: When set, the required time span in days (tolerance 1 day).
    :return: The per-file report.
    """
    lines: list[str] = []
    problems: list[str] = []

    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
            for _ in range(HEADER_ROWS - 1):
                next(reader)
        except StopIteration:
            return FileReport(path, False, ["no data: fewer rows than the 3-row header"])

        if "Time" not in header:
            return FileReport(path, False, ["not a GreenLight CSV: no Time column"])

        columns = [c for c in DECIDING_COLUMNS + INFO_COLUMNS if c in header]
        missing = [c for c in DECIDING_COLUMNS if c not in header]
        if missing:
            problems.append(f"missing deciding column(s): {', '.join(missing)}")
        index_of = {c: header.index(c) for c in columns}
        time_index = header.index("Time")

        trackers = {c: RunTracker() for c in columns}
        first_time: float | None = None
        prev_time: float | None = None
        step: float | None = None
        nonuniform_steps = 0
        n_rows = 0

        for row in reader:
            if not row or not row[time_index]:
                continue
            t = float(row[time_index])
            if prev_time is not None:
                dt = t - prev_time
                if dt <= 0:
                    problems.append(f"time axis not increasing at row {n_rows} (t={t})")
                    break
                if step is None:
                    step = dt
                elif dt != step:
                    nonuniform_steps += 1
            else:
                first_time = t
            prev_time = t

            for c in columns:
                trackers[c].feed(n_rows, float(row[index_of[c]]))
            n_rows += 1

    if n_rows < 2 or step is None or first_time is None or prev_time is None:
        return FileReport(path, False, ["fewer than 2 data rows"])

    span_days = (prev_time - first_time) / 86400
    lines.append(f"{n_rows} rows, step {step:g} s, span {span_days:.2f} days")

    if nonuniform_steps:
        problems.append(
            f"non-uniform time axis: {nonuniform_steps} irregular step(s) "
            "(see the pandas datetime64 converter bug in docs/SIM_DATA.md)"
        )
    if expect_days is not None and abs(span_days - expect_days) > 1:
        problems.append(f"span {span_days:.2f} days, expected ~{expect_days:g}")

    for c in columns:
        tr = trackers[c]
        run_days = (tr.best_length - 1) * step / 86400
        start_day = (first_time + tr.best_start * step) / 86400
        deciding = c in DECIDING_COLUMNS
        if deciding and run_days > max_const_days:
            problems.append(
                f"{c} constant for {run_days:.2f} days starting at day {start_day:.2f} "
                f"(stuck at {tr.best_value})"
            )
        elif run_days > max_const_days:
            lines.append(
                f"note: {c} constant for {run_days:.2f} days from day {start_day:.2f} (allowed)"
            )

    return FileReport(path, not problems, lines + problems)


def collect_csvs(targets: list[Path]) -> list[Path]:
    """Expand files and directories into the CSVs to validate."""
    found: list[Path] = []
    for target in targets:
        if target.is_dir():
            found.extend(sorted(target.rglob("*.csv")))
        elif target.is_file():
            found.append(target)
        else:
            sys.exit(f"No such file or directory: {target}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        default=[DEFAULT_TARGET],
        help=f"CSV files and/or directories to scan recursively (default: {DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--max-const-days",
        type=float,
        default=1.0,
        help="Longest tolerated constant run in tOut/vpOut/tSky, in days (default: 1)",
    )
    parser.add_argument(
        "--expect-days",
        type=float,
        default=None,
        help="Require the time span to be this many days, tolerance 1 (default: no check)",
    )
    args = parser.parse_args()

    csvs = collect_csvs(args.targets)
    if not csvs:
        sys.exit("No CSV files found.")

    failed = 0
    for path in csvs:
        report = validate_file(path, args.max_const_days, args.expect_days)
        verdict = "PASS" if report.ok else "FAIL"
        print(f"{verdict}  {path}")
        for line in report.lines:
            print(f"      {line}")
        failed += not report.ok

    print(f"\n{len(csvs) - failed}/{len(csvs)} files passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
