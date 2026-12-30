"""Tests for Stage D — build_simdata.

These cover config composition and scenario resolution only; nothing here invokes
GreenLight, so the suite stays fast and does not need the ``simdata`` extra.
"""

import datetime as dt
from pathlib import Path

import hydra
import pytest
import rootutils
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from src.simdata import weather
from src.simdata.locations import ALL_LOCATIONS, LOCATIONS, get_weather_csv_path
from src.simdata.pipeline import SimDataBuilder
from src.simdata.simulate import Scenario, build_param_mods
from src.simdata.weather import validate_weather_file


def _compose(overrides: list[str]):
    """Compose the Stage D root config with ``paths.root_dir`` pointing at the repo."""
    cfg = compose(config_name="build_simdata.yaml", return_hydra_config=True, overrides=overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
    return cfg


def test_build_simdata_config() -> None:
    """The root config composes and instantiates a SimDataBuilder."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = _compose([])
        assert cfg.simdata._target_ == "src.simdata.pipeline.SimDataBuilder"
        builder = hydra.utils.instantiate(cfg.simdata)
        assert isinstance(builder, SimDataBuilder)
        # reference: all 15 locations, both lamps, no overrides
        assert builder.label == "referenceSetting"
        assert builder.locations == ALL_LOCATIONS
        assert builder.lamp_types == ["hps", "led"]
        assert builder.param_overrides == {}
    GlobalHydra.instance().clear()


def test_scenario_override_composes() -> None:
    """`simdata=colder` inherits from base and applies its own overrides."""
    with initialize(version_base="1.3", config_path="../configs"):
        builder = hydra.utils.instantiate(_compose(["simdata=colder"]).simdata)
        assert builder.label == "colder"
        assert builder.locations == ["cal", "ams", "che"]
        assert builder.param_overrides == {"tSpNight": "16.5", "tSpDay": "17.5"}
        # inherited from base.yaml
        assert builder.season_length == 350
        assert builder.first_day == 270
    GlobalHydra.instance().clear()


def test_per_lamp_overrides_compose() -> None:
    """`simdata=ppfd400` carries distinct HPS and LED parameter sets."""
    with initialize(version_base="1.3", config_path="../configs"):
        builder = hydra.utils.instantiate(_compose(["simdata=ppfd400"]).simdata)
        assert builder.param_overrides_hps["thetaLampMax"] == "222.22222222222223"
        assert builder.param_overrides_led["thetaLampMax"] == "133.33333333333334"
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("name", ["reference", "heat_adjustment", "ppfd100", "warmer"])
def test_every_scenario_instantiates(name: str) -> None:
    """Each scenario config composes into a usable builder."""
    with initialize(version_base="1.3", config_path="../configs"):
        builder = hydra.utils.instantiate(_compose([f"simdata={name}"]).simdata)
        assert isinstance(builder, SimDataBuilder)
        assert builder.locations, "a scenario must resolve to at least one location"
        assert set(builder.locations) <= set(ALL_LOCATIONS)
    GlobalHydra.instance().clear()


def test_start_date_is_leap_year_aware() -> None:
    """first_day=270 resolves to 26 September in the 2020 reference year."""
    builder = SimDataBuilder(
        label="t", weather_dir="w", output_dir="o", version="v", first_day=270
    )
    assert builder.start_date.strftime("%m-%d") == "09-26"


def test_locations_default_to_all() -> None:
    """A null/empty location list means all 15 locations."""
    builder = SimDataBuilder(label="t", weather_dir="w", output_dir="o", version="v")
    assert builder.locations == ALL_LOCATIONS
    assert len(builder.locations) == 15


def test_scenario_overrides_for_lamp_type() -> None:
    """Lamp-specific overrides win over the shared set; otherwise the shared set applies."""
    shared = Scenario(label="s", locations=["ams"], param_overrides={"a": "1"})
    assert shared.overrides_for("hps") == {"a": "1"}
    assert shared.overrides_for("led") == {"a": "1"}

    split = Scenario(
        label="s",
        locations=["ams"],
        param_overrides={"a": "1"},
        param_overrides_hps={"b": "2"},
        param_overrides_led={"b": "3"},
    )
    assert split.overrides_for("hps") == {"b": "2"}
    assert split.overrides_for("led") == {"b": "3"}


def test_scenario_jobs_is_location_by_lamp() -> None:
    """Every (location, lamp) pair is scheduled exactly once."""
    scenario = Scenario(label="s", locations=["ams", "che"], lamp_types=["hps", "led"])
    jobs = scenario.jobs()
    assert len(jobs) == 4
    assert len(set(jobs)) == 4
    assert ("ams", "hps") in jobs


def test_build_param_mods_shape() -> None:
    """Overrides become one single-key mod dict each, in GreenLight's format."""
    assert build_param_mods({}) == []
    assert build_param_mods({"tSpDay": "17.5"}) == [{"tSpDay": {"definition": "17.5"}}]


def test_weather_paths_resolve_under_weather_dir() -> None:
    """Each location maps to <weather_dir>/<dir>/<csv>, matching get_weather.py's layout."""
    path = get_weather_csv_path("data/weather", "ams")
    assert path.parts[-2:] == (
        LOCATIONS["ams"]["dir"],
        LOCATIONS["ams"]["csv"],
    )


def _write_weather(path: Path, times: list[float]) -> Path:
    """Write a minimal formatted weather CSV with the given Time axis."""
    lines = ["Time,tOut", "Time since start of data,Outdoor temperature", "s,degC"]
    lines += [f"{t},10.0" for t in times]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_validate_weather_accepts_hourly(tmp_path: Path) -> None:
    """An hourly axis spanning the season passes validation."""
    times = [i * 3600.0 for i in range(49)]  # 2 days, hourly
    validate_weather_file(_write_weather(tmp_path / "w.csv", times), 2)


def test_validate_weather_rejects_collapsed_axis(tmp_path: Path) -> None:
    """The pandas>=3 datetime-resolution corruption is caught, not silently used.

    greenlight's converter assumes datetime64[ns]; under datetime64[us] every
    timestamp is ~1000x too small, so a 2-day file ends near 174 instead of 172800.
    """
    times = [0.0, 4.0, 7.0, 11.0, 14.0]
    with pytest.raises(RuntimeError, match="corrupt time axis"):
        validate_weather_file(_write_weather(tmp_path / "bad.csv", times), 2)


def test_validate_weather_rejects_wrong_span(tmp_path: Path) -> None:
    """An hourly file that covers the wrong number of days is rejected."""
    times = [i * 3600.0 for i in range(25)]  # only 1 day
    with pytest.raises(RuntimeError, match="corrupt time axis"):
        validate_weather_file(_write_weather(tmp_path / "short.csv", times), 350)


def test_valid_cache_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached file that validates is reused without reconverting."""
    cache = tmp_path / "_weather_cache"
    cache.mkdir()
    good = _write_weather(
        cache / "weather_ams_from_sep_26_000000.csv", [i * 3600.0 for i in range(49)]
    )

    def _fail(*args: object, **kwargs: object) -> str:
        raise AssertionError("should not reconvert a valid cache")

    monkeypatch.setattr(weather, "convert_weather", _fail)
    paths = weather.resolve_weather_files("w", ["ams"], dt.datetime(2020, 9, 26), 2, cache)
    assert paths == {"ams": str(good)}


@pytest.mark.parametrize(
    ("times", "season", "why"),
    [
        ([0.0, 4.0, 7.0, 11.0], 2, "collapsed axis from the pandas>=3 bug"),
        ([i * 3600.0 for i in range(25)], 350, "1-day cache reused for a 350-day run"),
    ],
)
def test_unusable_cache_is_discarded_and_reconverted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: list[float], season: int, why: str
) -> None:
    """An unusable cached file is deleted and regenerated rather than reused.

    The cache name encodes only the start date, so without this a short run's file
    (or one from the buggy converter) would be picked up by every later run.
    """
    cache = tmp_path / "_weather_cache"
    cache.mkdir()
    stale = _write_weather(cache / "weather_ams_from_sep_26_000000.csv", times)

    calls: list[int] = []

    def _fake_convert(*args: object, **kwargs: object) -> str:
        calls.append(1)
        return str(_write_weather(stale, [i * 3600.0 for i in range(season * 24 + 1)]))

    monkeypatch.setattr(weather, "convert_weather", _fake_convert)
    paths = weather.resolve_weather_files("w", ["ams"], dt.datetime(2020, 9, 26), season, cache)
    assert calls == [1], f"expected a reconversion ({why})"
    assert paths == {"ams": str(stale)}


def test_missing_weather_dir_raises() -> None:
    """run() fails fast, and points at the fetch script, when weather is absent."""
    builder = SimDataBuilder(
        label="t", weather_dir="/nonexistent/weather", output_dir="o", version="v"
    )
    with pytest.raises(FileNotFoundError, match=r"get_weather\.py"):
        builder.run()


# ---------------------------------------------------------------------------
# scripts/validate_simdata.py — the frozen-weather detector
# ---------------------------------------------------------------------------


def _load_validator():
    """Import scripts/validate_simdata.py (scripts/ is not a package)."""
    import importlib.util

    root = rootutils.find_root(indicator=".project-root")
    spec = importlib.util.spec_from_file_location(
        "validate_simdata", root / "scripts" / "validate_simdata.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_sim_csv(
    path: Path,
    n_hours: int,
    freeze_from: int | None = None,
    times: list[float] | None = None,
) -> Path:
    """Write a minimal simulation CSV whose weather varies, or freezes at an hour.

    Every deciding column gets a unique value per row (like real weather); from
    ``freeze_from`` on, rows repeat that hour's values (the stale-cache symptom).
    """
    lines = [
        "Time,tAir,iGlob,tOut,vpOut,wind,tSky,co2Out,isDay",
        ",".join(["desc"] * 9),
        ",".join(["unit"] * 9),
    ]
    for i in range(n_hours):
        t = times[i] if times is not None else i * 3600.0
        j = min(i, freeze_from) if freeze_from is not None else i
        lines.append(
            f"{t},{20 + 0.01 * i},{100 * (j % 24 > 6)},{10 + 0.1 * j},"
            f"{900 + 1.3 * j},{1 + (j % 30) / 10},{-3 - 0.1 * j},{700 + 0.7 * j},{j % 24 > 6:d}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_validator_passes_varying_weather(tmp_path: Path) -> None:
    """A file whose outdoor drivers keep varying passes."""
    validator = _load_validator()
    report = validator.validate_file(
        _write_sim_csv(tmp_path / "ok.csv", 5 * 24 + 1), max_const_days=1.0, expect_days=5
    )
    assert report.ok, report.lines


def test_validator_fails_frozen_weather(tmp_path: Path) -> None:
    """Weather frozen partway through (the stale-cache bug) fails on the deciding columns.

    This reproduces the released ams_hps_referenceSetting.csv failure: a 3-day
    weather table under a longer simulation, every outdoor driver held at its
    day-3 value from there on.
    """
    validator = _load_validator()
    csv_path = _write_sim_csv(tmp_path / "frozen.csv", 10 * 24 + 1, freeze_from=3 * 24)
    report = validator.validate_file(csv_path, max_const_days=1.0, expect_days=10)
    assert not report.ok
    text = "\n".join(report.lines)
    for column in ("tOut", "vpOut", "tSky"):
        assert f"{column} constant for" in text
    assert "day 3.00" in text


def test_validator_tolerates_legitimate_constants(tmp_path: Path) -> None:
    """Long constant runs in iGlob/wind/isDay (polar night, calm spells) do not fail."""
    validator = _load_validator()
    path = tmp_path / "polar.csv"
    lines = [
        "Time,iGlob,tOut,vpOut,wind,tSky,isDay",
        ",".join(["desc"] * 7),
        ",".join(["unit"] * 7),
    ]
    for i in range(5 * 24 + 1):  # 5 days of polar night: iGlob 0, wind calm throughout
        lines.append(f"{i * 3600.0},0,{-20 + 0.1 * i},{200 + 0.9 * i},1.0,{-30 - 0.1 * i},0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = validator.validate_file(path, max_const_days=1.0, expect_days=5)
    assert report.ok, report.lines
    assert any("iGlob constant" in line and "allowed" in line for line in report.lines)


def test_validator_fails_nonuniform_time_axis(tmp_path: Path) -> None:
    """An irregular Time axis (the pandas datetime64 collapse) is reported."""
    validator = _load_validator()
    times = [0.0, 3600.0, 7000.0] + [7000.0 + (i + 1) * 3600.0 for i in range(3 * 24)]
    csv_path = _write_sim_csv(tmp_path / "warped.csv", len(times), times=times)
    report = validator.validate_file(csv_path, max_const_days=1.0, expect_days=None)
    assert not report.ok
    assert any("non-uniform time axis" in line for line in report.lines)


def test_validator_fails_wrong_span(tmp_path: Path) -> None:
    """A file much shorter than the expected season fails the span check."""
    validator = _load_validator()
    report = validator.validate_file(
        _write_sim_csv(tmp_path / "short.csv", 3 * 24 + 1), max_const_days=1.0, expect_days=350
    )
    assert not report.ok
    assert any("expected ~350" in line for line in report.lines)
