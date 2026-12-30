"""The 15 world locations and their EnergyPlus weather files.

Maps the short location codes used throughout the pipeline (and in the original
MATLAB study) to the EnergyPlus directory/CSV names. Populate the weather
directory with ``scripts/get_weather.py``.
"""

from pathlib import Path

# code -> {name, dir, csv}. The directory layout matches the GreenLight v1 tree,
# which scripts/get_weather.py preserves when copying into data/weather/.
LOCATIONS: dict[str, dict[str, str]] = {
    "ams": {
        "name": "Amsterdam, NL",
        "dir": "NLD_Amsterdam.062400_IWEC",
        "csv": "NLD_Amsterdam.062400_IWECEPW.csv",
    },
    "cal": {
        "name": "Calgary, CA",
        "dir": "CAN_AB_Calgary.718770_CWEC",
        "csv": "CAN_AB_Calgary.718770_CWECEPW.csv",
    },
    "win": {
        "name": "Windsor, CA",
        "dir": "CAN_ON_Windsor.715380_CWEC",
        "csv": "CAN_ON_Windsor.715380_CWECEPW.csv",
    },
    "bei": {
        "name": "Beijing, CN",
        "dir": "CHN_Beijing.Beijing.545110_CSWD",
        "csv": "CHN_Beijing.Beijing.545110_CSWDEPW.csv",
    },
    "sha": {
        "name": "Shanghai, CN",
        "dir": "CHN_Shanghai.Shanghai.583620_CSWD",
        "csv": "CHN_Shanghai.Shanghai.583620_CSWDEPW.csv",
    },
    "che": {
        "name": "Chengdu, CN",
        "dir": "CHN_Sichuan.Chengdu.562940_CSWD",
        "csv": "CHN_Sichuan.Chengdu.562940_CSWDEPW.csv",
    },
    "uru": {
        "name": "Urumqi, CN",
        "dir": "CHN_Xinjiang.Uygur.Urumqi.514630_CSWD",
        "csv": "CHN_Xinjiang.Uygur.Urumqi.514630_CSWDEPW.csv",
    },
    "ven": {
        "name": "Venice, IT",
        "dir": "ITA_Venice.161050_IWEC",
        "csv": "ITA_Venice.161050_IWECEPW.csv",
    },
    "tok": {
        "name": "Tokyo, JP",
        "dir": "JPN_Tokyo.Hyakuri.477150_IWEC",
        "csv": "JPN_Tokyo.Hyakuri.477150_IWECEPW.csv",
    },
    "ark": {
        "name": "Arkhangelsk, RU",
        "dir": "RUS_Arkhangelsk.225500_IWEC",
        "csv": "RUS_Arkhangelsk.225500_IWECEPW.csv",
    },
    "mos": {
        "name": "Moscow, RU",
        "dir": "RUS_Moscow.276120_IWEC",
        "csv": "RUS_Moscow.276120_IWECEPW.csv",
    },
    "stp": {
        "name": "St. Petersburg, RU",
        "dir": "RUS_Saint-Petersburg.260630_IWEC",
        "csv": "RUS_Saint-Petersburg.260630_IWECEPW.csv",
    },
    "sam": {
        "name": "Samara, RU",
        "dir": "RUS_Samara.289000_IWEC",
        "csv": "RUS_Samara.289000_IWECEPW.csv",
    },
    "kir": {
        "name": "Kiruna, SE",
        "dir": "SWE_Kiruna.020440_IWEC",
        "csv": "SWE_Kiruna.020440_IWECEPW.csv",
    },
    "anc": {
        "name": "Anchorage, US",
        "dir": "USA_AK_Anchorage-Merrill.Field.702735_TMY3",
        "csv": "USA_AK_Anchorage-Merrill.Field.702735_TMY3EPW.csv",
    },
}

# All 15 locations — used by the reference and heat-adjustment scenarios.
ALL_LOCATIONS = list(LOCATIONS)

# Climate subset used by the parameter-variation scenarios (matching the MATLAB study).
SUBSET_LOCATIONS = ["cal", "ams", "che"]


def get_weather_csv_path(weather_dir: str | Path, location_key: str) -> Path:
    """Return the EnergyPlus CSV path for one location.

    :param weather_dir: Directory holding the per-location weather folders.
    :param location_key: Short location code, e.g. ``"ams"``.
    :return: Path to the location's ``*EPW.csv``.
    """
    loc = LOCATIONS[location_key]
    return Path(weather_dir) / loc["dir"] / loc["csv"]
