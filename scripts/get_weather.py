"""Copy the EnergyPlus weather inputs into ``data/weather/``.

Stage D (``src/build_simdata.py``) drives GreenLight with EnergyPlus weather records
for 15 world locations. Those files ship with the **GreenLight v1** repository, which
is the only place they exist: GreenLight-v2 bundles Amsterdam only. This script
copies the 15 ``*EPW.csv`` files into this repo so the stage no longer depends on a
sibling checkout being present.

The location-directory layout is preserved, because ``src/simdata/locations.py``
resolves each file as ``<weather_dir>/<location_dir>/<csv>``.

Licence note: 8 of the 15 locations are ASHRAE IWEC data whose licence forbids
transfer to third parties, so their ``ASHRAE_Copyright_and_IWEC_License.txt`` is
copied alongside the data it governs. ``data/`` is gitignored in its entirety
(``.gitignore``), which keeps these files local — **do not add a negation rule for
``data/weather/``**.

Run::

    uv run python scripts/get_weather.py
    uv run python scripts/get_weather.py --source /path/to/GreenLight/Code/inputs/energyPlus/data
    uv run python scripts/get_weather.py --force
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The GreenLight v1 weather directory, by default a sibling checkout of this repo.
DEFAULT_SOURCE = REPO_ROOT.parent / "GreenLight" / "Code" / "inputs" / "energyPlus" / "data"
DEFAULT_DEST = REPO_ROOT / "data" / "weather"

LICENSE_NAME = "ASHRAE_Copyright_and_IWEC_License.txt"

# (location directory, EPW csv) for the 15 locations, mirroring
# src/simdata/locations.py. Kept explicit so the script copies exactly what the
# stage reads, and nothing else (the source tree also holds .epw/.stat/.mat files).
WEATHER_FILES: list[tuple[str, str]] = [
    ("NLD_Amsterdam.062400_IWEC", "NLD_Amsterdam.062400_IWECEPW.csv"),
    ("CAN_AB_Calgary.718770_CWEC", "CAN_AB_Calgary.718770_CWECEPW.csv"),
    ("CAN_ON_Windsor.715380_CWEC", "CAN_ON_Windsor.715380_CWECEPW.csv"),
    ("CHN_Beijing.Beijing.545110_CSWD", "CHN_Beijing.Beijing.545110_CSWDEPW.csv"),
    ("CHN_Shanghai.Shanghai.583620_CSWD", "CHN_Shanghai.Shanghai.583620_CSWDEPW.csv"),
    ("CHN_Sichuan.Chengdu.562940_CSWD", "CHN_Sichuan.Chengdu.562940_CSWDEPW.csv"),
    (
        "CHN_Xinjiang.Uygur.Urumqi.514630_CSWD",
        "CHN_Xinjiang.Uygur.Urumqi.514630_CSWDEPW.csv",
    ),
    ("ITA_Venice.161050_IWEC", "ITA_Venice.161050_IWECEPW.csv"),
    ("JPN_Tokyo.Hyakuri.477150_IWEC", "JPN_Tokyo.Hyakuri.477150_IWECEPW.csv"),
    ("RUS_Arkhangelsk.225500_IWEC", "RUS_Arkhangelsk.225500_IWECEPW.csv"),
    ("RUS_Moscow.276120_IWEC", "RUS_Moscow.276120_IWECEPW.csv"),
    ("RUS_Saint-Petersburg.260630_IWEC", "RUS_Saint-Petersburg.260630_IWECEPW.csv"),
    ("RUS_Samara.289000_IWEC", "RUS_Samara.289000_IWECEPW.csv"),
    ("SWE_Kiruna.020440_IWEC", "SWE_Kiruna.020440_IWECEPW.csv"),
    (
        "USA_AK_Anchorage-Merrill.Field.702735_TMY3",
        "USA_AK_Anchorage-Merrill.Field.702735_TMY3EPW.csv",
    ),
]


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("GREENLIGHT_WEATHER", DEFAULT_SOURCE)),
        help=f"GreenLight v1 weather directory (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--dest", type=Path, default=DEFAULT_DEST, help=f"destination (default: {DEFAULT_DEST})"
    )
    parser.add_argument("--force", action="store_true", help="re-copy files that already exist")
    return parser.parse_args()


def main() -> None:
    """Copy the 15 EnergyPlus weather CSVs (and their licences) into ``data/weather/``."""
    args = parse_args()

    if not args.source.is_dir():
        sys.exit(
            f"Weather source not found: {args.source}\n"
            "These files ship with the GreenLight v1 repository "
            "(https://github.com/davkat1/GreenLight), under "
            "Code/inputs/energyPlus/data.\n"
            "Pass --source <GreenLight-v1>/Code/inputs/energyPlus/data, "
            "or set $GREENLIGHT_WEATHER."
        )

    print(f"Source: {args.source}\nDest:   {args.dest}\n")

    copied, skipped, missing, total_bytes = 0, 0, [], 0

    for loc_dir, csv_name in WEATHER_FILES:
        src = args.source / loc_dir / csv_name
        dst = args.dest / loc_dir / csv_name

        if not src.is_file():
            missing.append(f"{loc_dir}/{csv_name}")
            continue

        if dst.is_file() and not args.force:
            skipped += 1
            total_bytes += dst.stat().st_size
            print(f"[skip] {loc_dir}/{csv_name}")
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        total_bytes += dst.stat().st_size
        print(f"[copy] {loc_dir}/{csv_name} ({dst.stat().st_size / 1e6:.1f} MB)")

        # Carry the licence next to the data it governs (IWEC locations only).
        license_src = args.source / loc_dir / LICENSE_NAME
        if license_src.is_file():
            shutil.copy2(license_src, dst.parent / LICENSE_NAME)

    print(f"\nCopied {copied}, skipped {skipped}, total {total_bytes / 1e6:.1f} MB in {args.dest}")

    if missing:
        print(f"\nWARNING: {len(missing)} file(s) not found in the source tree:")
        for name in missing:
            print(f"  {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
