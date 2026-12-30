"""Tests for the GreenLight data layer.

Everything runs on synthetic CSVs and a synthetic registry written to ``tmp_path``, so
the suite needs neither the gitignored world-sim corpus nor Stage A/B artifacts.
"""

import json
import tempfile
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pytest
import rootutils
import torch
import yaml
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from src.data.components.channels import (
    CROP_STATE,
    GT_BASE,
    GT_BASE_CROP,
    GT_BASE_CROP_HARVEST,
    SENSOR_CORE,
    YIELD_TARGETS,
    resolve_channels,
    target_indices,
)
from src.data.components.datasets import ForecastDataset, ImputationDataset, YieldDataset
from src.data.components.loader import discover_start_date, load_series, time_features
from src.data.components.mapping import NO_CONCEPT, ROLES, resolve_concept_ids
from src.data.components.normalization import DOMAIN_BOUNDS, ChannelNormalizer
from src.data.components.windowing import WindowIndex, WindowSpec
from src.data.greenlight_datamodule import GreenLightDataModule

CHANNELS = GT_BASE
# The yield corpus carries the target as an extra column past the inputs.
YIELD_CHANNELS = GT_BASE_CROP + YIELD_TARGETS
DT = 300.0  # 5-minute data, like the released dataset
START = "2020-09-26T00:00:00"  # Stage D default (first_day=270); synthetic CSVs have no provenance


def _write_csv(path: Path, n_rows: int, channels: tuple[str, ...] = CHANNELS) -> Path:
    """Write a synthetic world-sim CSV with the real three-row header and a BOM."""
    time_s = np.arange(n_rows, dtype=np.float64) * DT
    # Distinct per-channel ramps so a mis-ordered column is detectable.
    data = {c: np.arange(n_rows, dtype=np.float64) + 1000.0 * i for i, c in enumerate(channels)}
    body = pd.DataFrame({"Time": time_s, **data})

    header = ["Time", *channels]
    units = ["s", *["-" for _ in channels]]
    descriptions = ["Time since start of data", *[f"desc {c}" for c in channels]]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        fh.write(",".join(header) + "\n")
        fh.write(",".join(units) + "\n")
        fh.write(",".join(descriptions) + "\n")
        body.to_csv(fh, header=False, index=False)
    return path


def _write_registry(path: Path, iris: list[str]) -> Path:
    """Write a synthetic Stage A entity registry."""
    pd.DataFrame({"entity_id": range(len(iris)), "iri": iris}).to_parquet(path, index=False)
    return path


# ── channels ──────────────────────────────────────────────────────────────────
def test_channel_sets_are_sorted_and_sized() -> None:
    """The shipped sets match the sibling projects' regimes."""
    assert len(GT_BASE) == 22
    assert len(SENSOR_CORE) == 18
    assert len(GT_BASE_CROP) == 27
    assert list(GT_BASE_CROP) == sorted(GT_BASE_CROP)
    assert set(GT_BASE_CROP) == set(GT_BASE) | set(CROP_STATE)
    # The target must never be reachable as an input.
    assert not set(YIELD_TARGETS) & set(GT_BASE_CROP)
    assert list(GT_BASE) == sorted(GT_BASE), "channel order is the contract; keep it sorted"
    assert GT_BASE[0] == "co2Air"
    assert GT_BASE[-1] == "wind"
    assert "tGroPipe" in SENSOR_CORE
    assert "rParGhSun" not in SENSOR_CORE


def test_resolve_channels_and_targets() -> None:
    """Named sets resolve, explicit lists pass through, targets locate correctly."""
    assert resolve_channels("gt_base") == GT_BASE
    assert resolve_channels(["tAir", "vpAir"]) == ("tAir", "vpAir")
    with pytest.raises(KeyError, match="Unknown channel set"):
        resolve_channels("nope")

    idx = target_indices(GT_BASE)
    assert tuple(GT_BASE[i] for i in idx) == ("tAir", "vpAir", "co2Air")
    with pytest.raises(ValueError, match="not in the channel set"):
        target_indices(("tAir",), ("co2Air",))


# ── normalization ─────────────────────────────────────────────────────────────
def test_normalization_round_trip() -> None:
    """inverse_transform undoes transform, and bounds map to 0 and 1."""
    norm = ChannelNormalizer(("tAir", "co2Air"))
    physical = np.array([[-20.0, 0.0], [40.0, 5000.0], [10.0, 400.0]], dtype=np.float32)
    scaled = norm.transform(physical)
    np.testing.assert_allclose(scaled[0], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(scaled[1], [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(norm.inverse_transform(scaled), physical, rtol=1e-5)


def test_normalization_target_subset() -> None:
    """A target-only array can be inverted by naming its channels."""
    norm = ChannelNormalizer(GT_BASE)
    scaled = np.full((4, 1), 0.5, dtype=np.float32)
    physical = norm.inverse_transform(scaled, channels=["tAir"])
    np.testing.assert_allclose(physical, 10.0, atol=1e-4)  # midpoint of (-20, 40)


def test_unknown_channel_raises() -> None:
    """An unbounded channel fails loudly rather than scaling silently wrong."""
    with pytest.raises(KeyError, match="No normalization bounds"):
        ChannelNormalizer(("tAir", "totallyMadeUp"))


def test_every_base_channel_has_bounds() -> None:
    """Every shipped channel set, and the yield target, is covered by the bounds table."""
    for name in set(GT_BASE) | set(SENSOR_CORE) | set(GT_BASE_CROP) | set(YIELD_TARGETS):
        assert name in DOMAIN_BOUNDS, f"{name} missing from DOMAIN_BOUNDS"


# ── windowing ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("t", "lookback", "horizon", "stride", "expected"),
    [(8640, 24, 96, 1, 8521), (100, 10, 5, 1, 86), (100, 10, 5, 5, 18), (10, 10, 5, 1, 0)],
)
def test_window_count(t: int, lookback: int, horizon: int, stride: int, expected: int) -> None:
    """Window count follows (T - L - H) // stride + 1, and 0 when too short."""
    assert WindowSpec(lookback, horizon, stride=stride).count(t) == expected


def test_window_spec_validation() -> None:
    """Impossible geometries are rejected at construction."""
    with pytest.raises(ValueError, match="must be >= 1"):
        WindowSpec(0, 5)
    with pytest.raises(ValueError, match="label_len"):
        WindowSpec(10, 5, label_len=11)


def test_window_index_locates_within_series() -> None:
    """A global id resolves to the right series, and never crosses a boundary."""
    index = WindowIndex([3, 0, 2], stride=1)
    assert len(index) == 5
    assert [index.locate(i) for i in range(5)] == [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1)]
    assert index.locate(-1) == (2, 1)
    assert list(index.series_slice(0)) == [0, 1, 2]
    assert list(index.series_slice(1)) == []
    with pytest.raises(IndexError):
        index.locate(5)


# ── loader ────────────────────────────────────────────────────────────────────
def test_loader_reads_header_and_orders_channels(tmp_path: Path) -> None:
    """The 3-row header and BOM are handled, and channel order is canonical."""
    csv = _write_csv(tmp_path / "ams_hps_referenceSetting.csv", 50)
    # Request a deliberately non-CSV order to prove reordering.
    channels = ("tAir", "co2Air")
    series = load_series(csv, channels)

    assert series.values.shape == (50, 2)
    assert series.values.dtype == np.float32
    assert series.dt_seconds == pytest.approx(DT)
    # Column i must be the ramp written for that channel, in the requested order.
    for col, name in enumerate(channels):
        offset = 1000.0 * CHANNELS.index(name)
        np.testing.assert_allclose(series.values[:, col], np.arange(50) + offset, rtol=1e-5)


def test_loader_rejects_unknown_channel(tmp_path: Path) -> None:
    """Requesting a column the CSV lacks fails with a clear message."""
    csv = _write_csv(tmp_path / "s.csv", 20)
    with pytest.raises(ValueError, match="not present"):
        load_series(csv, ("tAir", "nopeChannel"))


def test_loader_resamples_by_mean(tmp_path: Path) -> None:
    """Mean-resampling coarsens the grid and averages within each block."""
    csv = _write_csv(tmp_path / "s.csv", 60)
    series = load_series(csv, ("tAir",), time_step_minutes=15)  # 5min -> 15min, factor 3
    assert series.values.shape == (20, 1)
    assert series.dt_seconds == pytest.approx(900.0)
    np.testing.assert_allclose(
        series.values[0, 0], np.mean([0, 1, 2]) + 1000.0 * CHANNELS.index("tAir"), rtol=1e-5
    )


def test_time_features_are_cyclic() -> None:
    """Time features are unit-circle pairs and repeat daily."""
    stamps = pd.Timestamp(START) + pd.to_timedelta([0.0, 86400.0, 43200.0], unit="s")
    feats = time_features(stamps)
    assert feats.shape == (3, 4)
    # Time-of-day repeats after exactly one day; day-of-year legitimately advances.
    np.testing.assert_allclose(feats[0, :2], feats[1, :2], atol=1e-6)
    assert not np.allclose(feats[0, 2:], feats[1, 2:])
    # Both pairs lie on the unit circle.
    np.testing.assert_allclose(feats[:, 0] ** 2 + feats[:, 1] ** 2, 1.0, atol=1e-6)
    np.testing.assert_allclose(feats[:, 2] ** 2 + feats[:, 3] ** 2, 1.0, atol=1e-6)


def test_time_features_use_true_calendar_phase() -> None:
    """The seasonal pair reflects the real date, not elapsed time since the start.

    A season beginning on 26 September must sit at that calendar phase; deriving it
    from elapsed seconds would place the series start at phase zero and shift the
    seasonal signal ~269 days away from the weather driving it.
    """
    stamps = pd.to_datetime([START])  # 26 Sep 2020 00:00, calendar day 270
    feats = time_features(stamps)
    phase = 2 * np.pi * (stamps.dayofyear[0] - 1) / 366.0  # 2020 is a leap year
    np.testing.assert_allclose(feats[0, 2:], [np.sin(phase), np.cos(phase)], atol=1e-6)
    assert not np.allclose(feats[0, 2:], [0.0, 1.0]), "phase 0 would mean elapsed-time encoding"
    # Midnight start still gives the time-of-day origin.
    np.testing.assert_allclose(feats[0, :2], [0.0, 1.0], atol=1e-6)


def test_start_date_discovered_from_provenance(tmp_path: Path) -> None:
    """Stage D's provenance.json supplies the start date without any config."""
    csv = _write_csv(tmp_path / "ams_hps_referenceSetting.csv", 20)
    (tmp_path / "provenance.json").write_text(
        json.dumps({"stage": "simdata", "start_date": START}), encoding="utf-8"
    )
    assert discover_start_date(csv) == pd.Timestamp(START)
    assert load_series(csv, ("tAir",)).start_date == pd.Timestamp(START)


def test_start_date_recovered_from_simulation_log(tmp_path: Path) -> None:
    """Runs whose provenance was not kept still yield a date, via the weather filename.

    The copied world-sim CSVs arrived without provenance.json, but every run ships a
    simulation log naming ``weather_<loc>_from_<mon>_<dd>_<hhmmss>.csv``.
    """
    csv = _write_csv(tmp_path / "ams_hps_referenceSetting.csv", 20)
    csv.with_name("ams_hps_referenceSetting_simulation_log.txt").write_text(
        "Loading model from /somewhere/energyPlus_formatted/weather_ams_from_sep_26_000000.csv\n",
        encoding="utf-8",
    )
    assert discover_start_date(csv) == pd.Timestamp("2020-09-26T00:00:00")


def test_provenance_wins_over_simulation_log(tmp_path: Path) -> None:
    """provenance.json is authoritative; the log is only a fallback."""
    csv = _write_csv(tmp_path / "ams_hps_referenceSetting.csv", 20)
    csv.with_name("ams_hps_referenceSetting_simulation_log.txt").write_text(
        "weather_ams_from_sep_26_000000.csv", encoding="utf-8"
    )
    (tmp_path / "provenance.json").write_text(
        json.dumps({"start_date": "2021-03-01T06:00:00"}), encoding="utf-8"
    )
    assert discover_start_date(csv) == pd.Timestamp("2021-03-01T06:00:00")


def test_missing_start_date_fails_loudly(tmp_path: Path) -> None:
    """With neither source the seasonal phase is unknowable, so it must not be guessed."""
    csv = _write_csv(tmp_path / "s.csv", 20)
    series = load_series(csv, ("tAir",))
    assert series.start_date is None
    with pytest.raises(ValueError, match="no start_date"):
        _ = series.timestamps


# ── datasets ──────────────────────────────────────────────────────────────────
def _series(tmp_path: Path, lengths: tuple[int, ...]) -> list:
    """Load one synthetic series per requested length."""
    return [
        load_series(_write_csv(tmp_path / f"s{i}.csv", n), CHANNELS, start_date=START)
        for i, n in enumerate(lengths)
    ]


def test_forecast_sample_shapes(tmp_path: Path) -> None:
    """Forecasting samples are channel-first with the documented shapes."""
    spec = WindowSpec(lookback=8, horizon=4)
    ds = ForecastDataset(
        series=_series(tmp_path, (40,)),
        channels=CHANNELS,
        spec=spec,
        target_indices=target_indices(CHANNELS),
    )
    assert len(ds) == spec.count(40)
    sample = ds[0]
    assert sample["x"].shape == (len(CHANNELS), 8)
    assert sample["y"].shape == (3, 4)
    assert sample["x_time"].shape == (8, 4)
    assert sample["y_time"].shape == (4, 4)
    assert sample["x"].dtype == torch.float32


def test_label_len_prefix_invariant(tmp_path: Path) -> None:
    """y's label prefix equals x's tail for the targets.

    The inference path builds a decoder input from the tail of ``x`` because it has no
    ground truth; that is only equivalent to training's ``y`` prefix if this holds.
    """
    label_len = 3
    ds = ForecastDataset(
        series=_series(tmp_path, (40,)),
        channels=CHANNELS,
        spec=WindowSpec(lookback=8, horizon=4, label_len=label_len),
        target_indices=target_indices(CHANNELS),
    )
    sample = ds[2]
    assert sample["y"].shape == (3, label_len + 4)
    expected = sample["x"][list(target_indices(CHANNELS)), -label_len:]
    torch.testing.assert_close(sample["y"][:, :label_len], expected)


def test_windows_never_cross_series(tmp_path: Path) -> None:
    """Every window lies inside one series, so counts add up exactly."""
    lengths = (30, 25, 40)
    spec = WindowSpec(lookback=6, horizon=3)
    ds = ForecastDataset(
        series=_series(tmp_path, lengths),
        channels=CHANNELS,
        spec=spec,
        target_indices=target_indices(CHANNELS),
    )
    assert ds.window_counts == [spec.count(n) for n in lengths]
    assert len(ds) == sum(ds.window_counts)
    # A series' channel offsets are unique, so the first value identifies the series.
    first_channel_base = ds[len(ds) - 1]["x"][0, 0].item()
    assert np.isfinite(first_channel_base)


def test_predict_mode_needs_only_lookback(tmp_path: Path) -> None:
    """Predict windows drop targets and use the T - L + 1 count."""
    spec = WindowSpec(lookback=8, horizon=4)
    ds = ForecastDataset(
        series=_series(tmp_path, (40,)),
        channels=CHANNELS,
        spec=spec,
        target_indices=target_indices(CHANNELS),
        predict_mode=True,
    )
    assert len(ds) == spec.count_predict(40) == 33
    sample = ds[0]
    assert "y" not in sample
    assert "y_time" not in sample
    assert sample["x"].shape == (len(CHANNELS), 8)


def test_imputation_sample_and_mask_semantics(tmp_path: Path) -> None:
    """Masked entries are zeroed in x, preserved in y, and flagged in mask."""
    ds = ImputationDataset(
        series=_series(tmp_path, (40,)),
        channels=CHANNELS,
        spec=WindowSpec(lookback=8, horizon=1),
        missing_rate=0.3,
    )
    sample = ds[0]
    assert sample["x"].shape == sample["y"].shape == sample["mask"].shape == (len(CHANNELS), 8)
    assert sample["mask"].dtype == torch.bool
    hidden = ~sample["mask"]
    assert torch.all(sample["x"][hidden] == 0.0)
    torch.testing.assert_close(sample["x"][sample["mask"]], sample["y"][sample["mask"]])


def test_imputation_mask_is_deterministic(tmp_path: Path) -> None:
    """The same index yields the same mask across instances, so workers agree."""
    kwargs = {
        "series": _series(tmp_path, (40,)),
        "channels": CHANNELS,
        "spec": WindowSpec(lookback=8, horizon=1),
        "missing_rate": 0.3,
        "seed": 7,
    }
    a, b = ImputationDataset(**kwargs), ImputationDataset(**kwargs)
    torch.testing.assert_close(a[5]["mask"].float(), b[5]["mask"].float())
    assert not torch.equal(a[5]["mask"], a[6]["mask"]), "different windows should differ"


@pytest.mark.parametrize("pattern", ["point", "block", "channel"])
def test_imputation_missing_rate_and_patterns(tmp_path: Path, pattern: str) -> None:
    """Each pattern hides roughly the requested fraction."""
    ds = ImputationDataset(
        series=_series(tmp_path, (200,)),
        channels=CHANNELS,
        spec=WindowSpec(lookback=24, horizon=1),
        missing_rate=0.25,
        missing_pattern=pattern,
        block_len=6,
    )
    hidden = np.mean([(~ds[i]["mask"]).float().mean().item() for i in range(30)])
    assert 0.10 < hidden < 0.45, f"{pattern}: hid {hidden:.3f}, expected near 0.25"


def test_imputation_rejects_bad_options(tmp_path: Path) -> None:
    """Out-of-range rates and unknown patterns are rejected."""
    common = {
        "series": _series(tmp_path, (40,)),
        "channels": CHANNELS,
        "spec": WindowSpec(lookback=8, horizon=1),
    }
    with pytest.raises(ValueError, match="missing_rate"):
        ImputationDataset(**common, missing_rate=1.0)
    with pytest.raises(ValueError, match="missing_pattern"):
        ImputationDataset(**common, missing_pattern="sometimes")


# ── yield dataset ─────────────────────────────────────────────────────────────
def _yield_series(tmp_path: Path, n_rows: int = 60) -> list:
    """Load one synthetic series carrying the crop channels and the yield target."""
    csv = _write_csv(tmp_path / "y.csv", n_rows, YIELD_CHANNELS)
    return [load_series(csv, YIELD_CHANNELS, start_date=START)]


def _yield_dataset(tmp_path: Path, horizon: int = 4, **kwargs) -> YieldDataset:
    """Build a YieldDataset over one synthetic series."""
    return YieldDataset(
        series=_yield_series(tmp_path),
        channels=YIELD_CHANNELS,
        spec=WindowSpec(lookback=8, horizon=horizon),
        n_inputs=len(GT_BASE_CROP),
        target_indices=[len(GT_BASE_CROP)],
        with_time_features=True,
        **kwargs,
    )


def test_yield_sample_shapes(tmp_path: Path) -> None:
    """A yield sample is channel-first inputs and a single number per target."""
    ds = _yield_dataset(tmp_path)
    sample = ds[0]
    assert sample["x"].shape == (len(GT_BASE_CROP), 8)
    assert sample["y"].shape == (1, 1), "the horizon collapses to one value per target"
    assert sample["x_time"].shape == (8, 4)
    assert sample["y_time"].shape == (4, 4)


def test_yield_target_never_reaches_the_input(tmp_path: Path) -> None:
    """The target-only channel is loaded but sliced out of ``x``.

    This is the property the whole task rests on: if the harvest rate leaked into the
    lookback the model would be reading its own answer.
    """
    ds = _yield_dataset(tmp_path)
    values = ds._values[0]
    assert values.shape[1] == len(YIELD_CHANNELS), "the target is loaded and scaled"
    assert ds[0]["x"].shape[0] == len(GT_BASE_CROP), "but never sliced into x"
    np.testing.assert_allclose(ds[0]["x"].numpy(), values[0:8, : len(GT_BASE_CROP)].T)


def test_yield_mean_matches_hand_computation(tmp_path: Path) -> None:
    """``y`` is exactly the mean of the target over the horizon."""
    ds = _yield_dataset(tmp_path, horizon=4)
    ti = len(GT_BASE_CROP)
    expected = ds._values[0][8:12, ti].mean()
    np.testing.assert_allclose(ds[0]["y"].numpy()[0, 0], expected, rtol=1e-6)


def test_yield_sum_differs_from_mean_by_the_horizon(tmp_path: Path) -> None:
    """``sum`` is the mean times the horizon, so the two are not interchangeable."""
    mean_ds = _yield_dataset(tmp_path, horizon=4, aggregate="mean")
    sum_ds = _yield_dataset(tmp_path, horizon=4, aggregate="sum")
    np.testing.assert_allclose(sum_ds[0]["y"].numpy(), mean_ds[0]["y"].numpy() * 4, rtol=1e-6)


def test_yield_mean_inverts_through_the_normalizer(tmp_path: Path) -> None:
    """A normalised mean maps back to the physical mean exactly.

    This is why ``mean`` is the default: it keeps the epoch-end physical metrics correct
    with no special casing, which a sum only would when the lower bound is zero.
    """
    ds = _yield_dataset(tmp_path, horizon=4)
    target = YIELD_TARGETS[0]
    physical = ds.normalizer.inverse_transform(ds[0]["y"].numpy().reshape(1, 1), channels=[target])
    raw = np.arange(60, dtype=np.float64) + 1000.0 * YIELD_CHANNELS.index(target)
    np.testing.assert_allclose(physical[0, 0], raw[8:12].mean(), rtol=1e-4)
    # The sum would have inverted correctly too, but only because this channel's lower
    # bound happens to be zero; the mean does not depend on that.
    assert DOMAIN_BOUNDS[target][0] == 0.0


def test_yield_rejects_bad_aggregate(tmp_path: Path) -> None:
    """An unknown reduction fails loudly rather than silently defaulting."""
    with pytest.raises(ValueError, match="aggregate must be one of"):
        _yield_dataset(tmp_path, aggregate="median")


def test_yield_predict_mode_omits_the_target(tmp_path: Path) -> None:
    """Inference windows need only the lookback."""
    ds = _yield_dataset(tmp_path, predict_mode=True)
    sample = ds[0]
    assert "y" not in sample
    assert sample["x"].shape == (len(GT_BASE_CROP), 8)


def test_n_inputs_is_validated(tmp_path: Path) -> None:
    """A nonsensical input width fails at construction."""
    with pytest.raises(ValueError, match="n_inputs must be in"):
        YieldDataset(
            series=_yield_series(tmp_path),
            channels=YIELD_CHANNELS,
            spec=WindowSpec(lookback=8, horizon=4),
            n_inputs=len(YIELD_CHANNELS) + 1,
            target_indices=[len(GT_BASE_CROP)],
        )


def test_forecast_is_unchanged_when_no_target_only_channels(tmp_path: Path) -> None:
    """Adding n_inputs must not perturb the tasks whose targets are also inputs."""
    spec = WindowSpec(lookback=8, horizon=4)
    series = _series(tmp_path, (40,))
    idx = list(target_indices(CHANNELS))
    default = ForecastDataset(series=series, channels=CHANNELS, spec=spec, target_indices=idx)
    explicit = ForecastDataset(
        series=series,
        channels=CHANNELS,
        spec=spec,
        target_indices=idx,
        n_inputs=len(CHANNELS),
    )
    for key in ("x", "y"):
        np.testing.assert_array_equal(default[3][key].numpy(), explicit[3][key].numpy())


# ── mapping ───────────────────────────────────────────────────────────────────
NS = "https://www.tno.nl/agrifood/ontology/common-greenhouse-ontology#"


def _mapping_doc(entries: dict[str, dict]) -> dict:
    return {"version": "test", "namespace": NS, "variables": entries}


def test_resolve_concept_ids(tmp_path: Path) -> None:
    """Both roles resolve to canonical ids, and gaps become -1."""
    registry = _write_registry(
        tmp_path / "entities.parquet", [f"{NS}GreenhouseAir", f"{NS}Temperature", f"{NS}CO2"]
    )
    mapping = tmp_path / "m.yaml"
    mapping.write_text(
        yaml.safe_dump(
            _mapping_doc(
                {
                    "tAir": {
                        "feature_of_interest": "cgo:GreenhouseAir",
                        "observed_property": "cgo:Temperature",
                    },
                    "co2Air": {
                        "feature_of_interest": "cgo:GreenhouseAir",
                        "observed_property": "cgo:CO2",
                    },
                    "tSky": {
                        "feature_of_interest": None,
                        "observed_property": None,
                        "status": "gap",
                    },
                }
            )
        ),
        encoding="utf-8",
    )

    ids, coverage = resolve_concept_ids(("tAir", "co2Air", "tSky"), mapping, registry)
    assert ids.shape == (3, len(ROLES))
    assert ids.dtype == np.int64
    # Column order is (Prop, FoI1, FoI2, Actuator); the old keys alias onto the first two.
    # No FoI2 or Actuator in this mapping, so the later roles are unresolved everywhere.
    assert ids[0].tolist() == [1, 0] + [NO_CONCEPT] * (len(ROLES) - 2)
    assert ids[1].tolist() == [2, 0] + [NO_CONCEPT] * (len(ROLES) - 2)
    assert ids[2].tolist() == [NO_CONCEPT] * len(ROLES)
    assert coverage.both_roles == 2
    assert coverage.no_roles == 1
    assert coverage.unmapped_channels == ["tSky"]


def test_unknown_iri_raises(tmp_path: Path) -> None:
    """An IRI absent from the registry is reported, not silently dropped."""
    registry = _write_registry(tmp_path / "entities.parquet", [f"{NS}GreenhouseAir"])
    mapping = tmp_path / "m.yaml"
    mapping.write_text(
        yaml.safe_dump(_mapping_doc({"tAir": {"feature_of_interest": "cgo:Nonexistent"}})),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in the ontology registry"):
        resolve_concept_ids(("tAir",), mapping, registry)


def test_uncovered_channel_raises(tmp_path: Path) -> None:
    """A channel with no mapping entry is an error, not an implicit gap."""
    registry = _write_registry(tmp_path / "entities.parquet", [f"{NS}GreenhouseAir"])
    mapping = tmp_path / "m.yaml"
    mapping.write_text(yaml.safe_dump(_mapping_doc({"tAir": {}})), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover channel"):
        resolve_concept_ids(("tAir", "vpAir"), mapping, registry)


def test_shipped_mapping_covers_base_channels() -> None:
    """The drafted mapping has an entry for every base channel."""
    path = (
        rootutils.find_root(indicator=".project-root")
        / "configs"
        / "mapping"
        / "variable_cgo_mapping_v0.1.yaml"
    )
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    covered = set(doc["variables"])
    missing = (set(GT_BASE) | set(SENSOR_CORE)) - covered
    assert not missing, f"mapping is missing {sorted(missing)}"


def test_v02_mapping_covers_the_crop_channels() -> None:
    """v0.2 extends v0.1 onto the plant side without disturbing the climate entries."""
    root = rootutils.find_root(indicator=".project-root") / "configs" / "mapping"
    v1 = yaml.safe_load((root / "variable_cgo_mapping_v0.1.yaml").read_text(encoding="utf-8"))
    v2 = yaml.safe_load((root / "variable_cgo_mapping_v0.2.yaml").read_text(encoding="utf-8"))

    missing = (set(GT_BASE_CROP) | set(YIELD_TARGETS)) - set(v2["variables"])
    assert not missing, f"v0.2 mapping is missing {sorted(missing)}"

    # A strict superset: every v0.1 entry survives byte for byte, so results produced
    # against v0.1 are unaffected by the extension.
    for name, entry in v1["variables"].items():
        assert v2["variables"][name] == entry, f"v0.2 changed the v0.1 entry for {name}"


def test_v03_mapping_only_adds_qualifiers() -> None:
    """v0.3 breaks the tied channel pairs with a third role and changes nothing else."""
    root = rootutils.find_root(indicator=".project-root") / "configs" / "mapping"
    v2 = yaml.safe_load((root / "variable_cgo_mapping_v0.2.yaml").read_text(encoding="utf-8"))
    v3 = yaml.safe_load((root / "variable_cgo_mapping_v0.3.yaml").read_text(encoding="utf-8"))

    assert set(v3["variables"]) == set(v2["variables"])
    qualified = {}
    for name, entry in v2["variables"].items():
        e3 = dict(v3["variables"][name])
        q = e3.pop("qualifier", None)
        e3.pop("qualifier_note", None)
        assert e3 == entry, f"v0.3 changed the v0.2 entry for {name}"
        if q is not None:
            qualified[name] = q
    assert qualified == {"iGlob": "cgo:Sunlight", "uIntLamp": "cgo:Canopy", "tSoOut": "cgo:Ground"}

    # The tied pairs now differ; their partners did not gain a qualifier.
    for a, b in (("iGlob", "dayRadSum"), ("uIntLamp", "uLamp"), ("tSoOut", "tSky")):
        assert v3["variables"][a] != v3["variables"][b]


def test_v11_mapping_adds_the_actuator_role(tmp_path: Path) -> None:
    """v1.1 adds the Actuator role and two corrections; every other entry is v1.0."""
    root = rootutils.find_root(indicator=".project-root") / "configs" / "mapping"
    v10 = yaml.safe_load((root / "variable_cgo_mapping_v1.0.yaml").read_text(encoding="utf-8"))
    v11 = yaml.safe_load((root / "variable_cgo_mapping_v1.1.yaml").read_text(encoding="utf-8"))

    assert v11["version"] == "v1.1"
    assert set(v11["variables"]) == set(v10["variables"])
    actuators = {}
    for name, old in v10["variables"].items():
        new = dict(v11["variables"][name])
        actuator = new.pop("Actuator", None)
        new.pop("Actuator_note", None)
        if actuator is not None:
            actuators[name] = actuator
        if name not in ("rParGhSun", "tGroPipe"):
            assert new == old, f"v1.1 changed the v1.0 entry for {name}"
    assert actuators == {
        "tAir": "cgo:HeatingPipe",
        "vpAir": "cgo:VentilationWindow",
        "co2Air": "cgo:CO2EnrichmentSystem",
        "rParGhSun": "cgo:ShadeScreen",
        "tPipe": "cgo:Boiler",
        "tGroPipe": "cgo:Boiler",
    }
    par = v11["variables"]["rParGhSun"]
    assert (par["Prop"], par["FoI1"], par["FoI2"]) == (
        "cgo:PAR",
        "cgo:GreenhouseAir",
        "cgo:Canopy",
    )
    assert v11["variables"]["tGroPipe"]["FoI1"] == "cgo:GrowingHeatingPipe"

    # The Actuator fills the fourth column, and no two forecast channels share every concept.
    iris = sorted({v for e in v11["variables"].values() for k, v in e.items() if k in ROLES and v})
    registry = _write_registry(
        tmp_path / "entities.parquet", [NS + iri.removeprefix("cgo:") for iri in iris]
    )
    ids, _ = resolve_concept_ids(tuple(GT_BASE), root / "variable_cgo_mapping_v1.1.yaml", registry)
    assert ids.shape == (len(GT_BASE), len(ROLES))
    column = ROLES.index("Actuator")
    with_actuator = {c for i, c in enumerate(GT_BASE) if ids[i, column] != NO_CONCEPT}
    assert with_actuator == {"tAir", "vpAir", "co2Air", "rParGhSun", "tPipe"}
    concepts = [tuple(sorted(x for x in row if x != NO_CONCEPT)) for row in ids.tolist()]
    live = [c for c in concepts if c]
    assert len(live) == len(set(live))


def test_v10_mapping_is_v03_under_the_new_role_names(tmp_path: Path) -> None:
    """v1.0 renames the role keys (Prop, FoI1, FoI2) and changes no concept."""
    root = rootutils.find_root(indicator=".project-root") / "configs" / "mapping"
    v3 = yaml.safe_load((root / "variable_cgo_mapping_v0.3.yaml").read_text(encoding="utf-8"))
    v10 = yaml.safe_load((root / "variable_cgo_mapping_v1.0.yaml").read_text(encoding="utf-8"))

    assert v10["version"] == "v1.0"
    assert set(v10["variables"]) == set(v3["variables"])
    renamed = {
        "observed_property": "Prop",
        "feature_of_interest": "FoI1",
        "qualifier": "FoI2",
        "qualifier_note": "FoI2_note",
    }
    for name, old in v3["variables"].items():
        expected = {renamed.get(k, k): v for k, v in old.items()}
        assert v10["variables"][name] == expected, f"v1.0 differs from v0.3 at {name}"
        assert not set(renamed) & set(v10["variables"][name]), f"old key left at {name}"

    # Both spellings resolve to the same concept ids, in (Prop, FoI1, FoI2) order.
    registry = _write_registry(
        tmp_path / "entities.parquet",
        [
            f"{NS}{c}"
            for c in (
                "GreenhouseAir",
                "Temperature",
                "Ground",
                "Sunlight",
                "Radiation",
                "WeatherCircumstance",
            )
        ],
    )
    old_doc = _mapping_doc({c: v3["variables"][c] for c in ("tAir", "tSoOut", "iGlob")})
    new_doc = _mapping_doc({c: v10["variables"][c] for c in ("tAir", "tSoOut", "iGlob")})
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(old_doc), encoding="utf-8")
    (tmp_path / "new.yaml").write_text(yaml.safe_dump(new_doc), encoding="utf-8")
    old_ids, _ = resolve_concept_ids(("tAir", "tSoOut", "iGlob"), tmp_path / "old.yaml", registry)
    new_ids, _ = resolve_concept_ids(("tAir", "tSoOut", "iGlob"), tmp_path / "new.yaml", registry)
    np.testing.assert_array_equal(old_ids, new_ids)
    pad = [NO_CONCEPT] * (len(ROLES) - 3)  # no Actuator before v1.1
    assert new_ids[0].tolist() == [1, 0, NO_CONCEPT, *pad]  # tAir: Temperature, GreenhouseAir
    assert new_ids[1].tolist() == [1, NO_CONCEPT, 2, *pad]  # tSoOut: Temperature, -, Ground


# ── datamodule ────────────────────────────────────────────────────────────────
def _datamodule(
    tmp_path: Path,
    n_series: int = 3,
    n_rows: int = 200,
    csv_channels: tuple[str, ...] = CHANNELS,
    **kwargs,
) -> GreenLightDataModule:
    """Build a datamodule over synthetic CSVs."""
    paths = [
        str(_write_csv(tmp_path / f"loc{i}_hps_referenceSetting.csv", n_rows, csv_channels))
        for i in range(n_series)
    ]
    options = {
        "lookback": 8,
        "horizon": 4,
        "batch_size": 4,
        "num_workers": 0,
        "start_date": START,
    } | kwargs
    return GreenLightDataModule(csv_paths=paths, **options)


def test_datamodule_chronological_split(tmp_path: Path) -> None:
    """Splits are disjoint, non-empty and cover every series."""
    dm = _datamodule(tmp_path)
    dm.setup()
    for split in (dm.data_train, dm.data_val, dm.data_test):
        assert len(split) > 0
    train, val, test = (set(s.indices) for s in (dm.data_train, dm.data_val, dm.data_test))
    assert not train & val
    assert not val & test
    assert not train & test

    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == (4, len(GT_BASE), 8)
    assert batch["y"].shape == (4, 3, 4)


def test_purge_gap_prevents_target_overlap(tmp_path: Path) -> None:
    """No train window's horizon reaches into the first val window's inputs."""
    dm = _datamodule(tmp_path, n_series=1, n_rows=200)
    dm.setup()
    spec = dm.spec
    train_starts = [dm.data_train.dataset.index.locate(i)[1] for i in dm.data_train.indices]
    val_starts = [dm.data_val.dataset.index.locate(i)[1] for i in dm.data_val.indices]
    last_train_target_end = max(train_starts) + spec.total
    assert last_train_target_end <= min(val_starts), (
        f"train horizon reaches {last_train_target_end} but val inputs start at {min(val_starts)}"
    )


def test_purge_gap_zero_reproduces_contiguous_split(tmp_path: Path) -> None:
    """purge_gap=0 gives a contiguous split."""
    dm = _datamodule(tmp_path, n_series=1, purge_gap=0)
    dm.setup()
    n_total = len(dm.data_train) + len(dm.data_val) + len(dm.data_test)
    assert n_total == len(dm.data_train.dataset)

    purged = _datamodule(tmp_path, n_series=1)
    purged.setup()
    assert len(purged.data_train) < len(dm.data_train)


def test_datamodule_by_location_split(tmp_path: Path) -> None:
    """Whole series are held out, and no series appears in two splits."""
    dm = _datamodule(tmp_path, n_series=4, split_strategy="by_location")
    dm.setup()
    names = [set(s.series_names) for s in (dm.data_train, dm.data_val, dm.data_test)]
    assert all(names), "each split needs at least one series"
    assert not names[0] & names[1]
    assert not names[1] & names[2]
    assert not names[0] & names[2]


def test_by_location_falls_back_when_too_few_series(tmp_path: Path) -> None:
    """Fewer than 3 series cannot be split by location, so it falls back."""
    dm = _datamodule(tmp_path, n_series=2, split_strategy="by_location")
    dm.setup()
    for split in (dm.data_train, dm.data_val, dm.data_test):
        assert len(split) > 0


def test_datamodule_imputation_task(tmp_path: Path) -> None:
    """The imputation task yields masks through the dataloader."""
    dm = _datamodule(tmp_path, task="imputation", horizon=1, missing_rate=0.25)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["mask"].shape == (4, len(GT_BASE), 8)
    assert batch["x"].shape == batch["mask"].shape
    assert batch["mask"].dtype == torch.bool


def test_predict_dataloader_has_no_targets(tmp_path: Path) -> None:
    """The inference path produces inputs only."""
    dm = _datamodule(tmp_path)
    dm.setup()
    batch = next(iter(dm.predict_dataloader()))
    assert "y" not in batch
    assert batch["x"].shape == (4, len(GT_BASE), 8)


def test_datamodule_metadata_for_model(tmp_path: Path) -> None:
    """Metadata the LightningModule reads in setup() is exposed and correct."""
    dm = _datamodule(tmp_path)
    with pytest.raises(RuntimeError, match="after setup"):
        _ = dm.dt_seconds
    dm.setup()
    assert dm.n_channels == len(GT_BASE)
    assert dm.channel_names == GT_BASE
    assert tuple(dm.channel_names[i] for i in dm.target_indices) == ("tAir", "vpAir", "co2Air")
    assert dm.n_roles == len(ROLES)
    assert dm.n_time_features == 4
    assert dm.dt_seconds == pytest.approx(DT)
    # No mapping configured -> the naive baseline, so concept ids are absent.
    assert not dm.has_concept_ids
    with pytest.raises(RuntimeError, match="mapping_path"):
        _ = dm.concept_ids


def test_datamodule_exposes_concept_ids(tmp_path: Path) -> None:
    """With a mapping, concept_ids is an (N, len(ROLES)) int64 tensor ready for the lookup."""
    registry = _write_registry(
        tmp_path / "entities.parquet", [f"{NS}{name}" for name in ("GreenhouseAir", "Temperature")]
    )
    mapping = tmp_path / "m.yaml"
    mapping.write_text(
        yaml.safe_dump(
            _mapping_doc(
                {
                    c: (
                        {
                            "feature_of_interest": "cgo:GreenhouseAir",
                            "observed_property": "cgo:Temperature",
                        }
                        if c == "tAir"
                        else {"feature_of_interest": None, "observed_property": None}
                    )
                    for c in GT_BASE
                }
            )
        ),
        encoding="utf-8",
    )
    dm = _datamodule(tmp_path, mapping_path=str(mapping), registry_path=str(registry))
    dm.setup()

    ids = dm.concept_ids
    assert ids.shape == (len(GT_BASE), len(ROLES))
    assert ids.dtype == torch.int64
    assert ids[GT_BASE.index("tAir")].tolist() == [1, 0] + [NO_CONCEPT] * (len(ROLES) - 2)

    # The lookup contract: negative ids must be accepted and map to the padding row.
    from src.models.components.cgo2vec_lookup import CGO2VecLookup

    weight = torch.cat([torch.randn(2, 5), torch.zeros(1, 5)])
    lookup = CGO2VecLookup(weight, padding_idx=2)
    out = lookup(ids)
    assert out.shape == (len(GT_BASE), len(ROLES), 5)
    torch.testing.assert_close(out[GT_BASE.index("tSky")], torch.zeros(len(ROLES), 5))


def test_datamodule_rejects_bad_options(tmp_path: Path) -> None:
    """Unknown task and split strategy fail at construction."""
    with pytest.raises(ValueError, match="task must be"):
        _datamodule(tmp_path, task="clustering")
    with pytest.raises(ValueError, match="split_strategy must be"):
        _datamodule(tmp_path, split_strategy="random")


def test_setup_is_idempotent(tmp_path: Path) -> None:
    """Calling setup() per stage must not re-split."""
    dm = _datamodule(tmp_path)
    dm.setup("fit")
    n_train = len(dm.data_train)
    dm.setup("test")
    assert len(dm.data_train) == n_train


# ── configs ───────────────────────────────────────────────────────────────────
# Each data config, the task it declares and the channel count that task uses. Spelled
# out per config rather than derived, because the channel set is a deliberate per-task
# choice: imputation drops the five GT_BASE channels that are constant, deterministic or
# exactly collinear, which would otherwise be free wins diluting a per-channel metric.
DATA_CONFIGS = [
    ("greenlight", "forecast", len(GT_BASE)),
    ("greenlight_imputation", "imputation", len(SENSOR_CORE)),
    ("greenlight_imputation_loco", "imputation", len(SENSOR_CORE)),
    ("greenlight_imputation_channel", "imputation", len(SENSOR_CORE)),
    ("greenlight_imputation_block", "imputation", len(SENSOR_CORE)),
    ("greenlight_imputation_point", "imputation", len(SENSOR_CORE)),
    ("greenlight_yield", "yield", len(GT_BASE_CROP_HARVEST)),
]


@pytest.mark.parametrize(("name", "task", "n_channels"), DATA_CONFIGS)
def test_data_config_composes(name: str, task: str, n_channels: int) -> None:
    """Each data config composes and instantiates the datamodule."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml", return_hydra_config=True, overrides=[f"data={name}"]
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.data._target_ == "src.data.greenlight_datamodule.GreenLightDataModule"
        dm = hydra.utils.instantiate(cfg.data)
        assert isinstance(dm, GreenLightDataModule)
        assert dm.hparams.task == task
        assert dm.n_channels == n_channels
        if task == "yield":
            # the past harvest is an input since 2026-10-23: the target is a plain channel
            assert dm.target_only == ()
            assert dm.target_indices == (GT_BASE_CROP_HARVEST.index("mcFruitHar"),)
            assert len(dm.hparams.csv_paths) == 8  # the healthy sites
        else:
            assert dm.target_only == ()
        if task == "imputation":
            # Nothing may be pinned observed and scored at once, or the headline would
            # average over channels that were never hidden.
            assert not set(dm.scored_channels or ()) & set(dm.hparams.always_observed or ())
    GlobalHydra.instance().clear()


# ── datamodule: the yield task ────────────────────────────────────────────────
def _yield_datamodule(tmp_path: Path, **kwargs) -> GreenLightDataModule:
    """Build a datamodule configured for the yield task over synthetic CSVs."""
    options = {
        "channels": "gt_base_crop",
        "targets": list(YIELD_TARGETS),
        "task": "yield",
        "with_time_features": False,
    } | kwargs
    return _datamodule(tmp_path, csv_channels=YIELD_CHANNELS, **options)


def test_yield_datamodule_metadata(tmp_path: Path) -> None:
    """Target-only channels widen channel_names but not the model's N axis."""
    dm = _yield_datamodule(tmp_path)
    assert dm.n_channels == len(GT_BASE_CROP), "n_channels is the input width"
    assert dm.target_only == YIELD_TARGETS
    assert dm.channel_names == GT_BASE_CROP + YIELD_TARGETS
    assert dm.target_indices == (len(GT_BASE_CROP),)
    # The name the LightningModule derives for its physical metrics.
    assert [dm.channel_names[i] for i in dm.target_indices] == list(YIELD_TARGETS)


def test_yield_datamodule_batch_shapes(tmp_path: Path) -> None:
    """Batches carry inputs only, and one number per target."""
    dm = _yield_datamodule(tmp_path)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == (4, len(GT_BASE_CROP), 8)
    assert batch["y"].shape == (4, 1, 1)
    assert "x_time" not in batch, "time features are off for this task"


def test_yield_concept_ids_cover_inputs_only(tmp_path: Path) -> None:
    """The prior is defined over the input channels, matching x's N axis."""
    registry = _write_registry(
        tmp_path / "entities.parquet", [f"{NS}{n}" for n in ("Fruit", "Biomass")]
    )
    mapping = tmp_path / "m.yaml"
    mapping.write_text(
        yaml.safe_dump(
            _mapping_doc(
                {
                    c: {"feature_of_interest": "cgo:Fruit", "observed_property": "cgo:Biomass"}
                    for c in GT_BASE_CROP
                }
            )
        ),
        encoding="utf-8",
    )
    dm = _yield_datamodule(tmp_path, mapping_path=str(mapping), registry_path=str(registry))
    dm.setup()
    assert dm.has_concept_ids
    assert dm.concept_ids.shape == (dm.n_channels, len(ROLES))
    assert dm.concept_ids.shape[0] == next(iter(dm.train_dataloader()))["x"].shape[1]


def test_yield_normalizer_spans_the_target(tmp_path: Path) -> None:
    """The normalizer covers target-only channels so physical metrics can invert."""
    dm = _yield_datamodule(tmp_path)
    assert dm.normalizer.channels == GT_BASE_CROP + YIELD_TARGETS
    scaled = np.full((2, 1), 0.5, dtype=np.float32)
    physical = dm.normalizer.inverse_transform(scaled, channels=list(YIELD_TARGETS))
    lo, hi = DOMAIN_BOUNDS[YIELD_TARGETS[0]]
    np.testing.assert_allclose(physical, (lo + hi) / 2, rtol=1e-4)


def test_unknown_task_rejected(tmp_path: Path) -> None:
    """The task switch is closed."""
    with pytest.raises(ValueError, match="task must be one of"):
        _datamodule(tmp_path, task="regression")


# ── named leave-one-location-out ──────────────────────────────────────────────
def _loc_names(dm: GreenLightDataModule) -> list[set[str]]:
    return [
        {n.split("_")[0] for n in s.series_names}
        for s in (dm.data_train, dm.data_val, dm.data_test)
    ]


def test_named_holdout_goes_to_test_and_rotation_picks_val(tmp_path: Path) -> None:
    """holdout -> test; the series after it in csv_paths order -> val; the rest train."""
    dm = _datamodule(
        tmp_path, n_series=4, split_strategy="by_location", holdout_locations=["loc2"]
    )
    dm.setup()
    train, val, test = _loc_names(dm)
    assert test == {"loc2"}
    assert val == {"loc3"}
    assert train == {"loc0", "loc1"}


def test_named_holdout_rotation_wraps_around(tmp_path: Path) -> None:
    """Holding out the last series validates on the first one."""
    dm = _datamodule(
        tmp_path, n_series=4, split_strategy="by_location", holdout_locations=["loc3"]
    )
    dm.setup()
    train, val, test = _loc_names(dm)
    assert (test, val, train) == ({"loc3"}, {"loc0"}, {"loc1", "loc2"})


def test_named_holdout_with_val_locations(tmp_path: Path) -> None:
    """An explicit val_locations overrides the rotation."""
    dm = _datamodule(
        tmp_path,
        n_series=4,
        split_strategy="by_location",
        holdout_locations=["loc0"],
        val_locations=["loc2"],
    )
    dm.setup()
    train, val, test = _loc_names(dm)
    assert (test, val, train) == ({"loc0"}, {"loc2"}, {"loc1", "loc3"})


def test_named_holdout_rejects_unknown_and_overlapping_codes(tmp_path: Path) -> None:
    """Typos and holdout/val overlap fail loudly, naming the loaded codes."""
    dm = _datamodule(tmp_path, n_series=3, split_strategy="by_location", holdout_locations=["ams"])
    with pytest.raises(ValueError, match="holdout_locations"):
        dm.setup()
    dm = _datamodule(
        tmp_path,
        n_series=3,
        split_strategy="by_location",
        holdout_locations=["loc0"],
        val_locations=["loc0"],
    )
    with pytest.raises(ValueError, match="overlap"):
        dm.setup()


def test_named_holdout_falls_back_below_three_series(tmp_path: Path) -> None:
    """One series on disk: the named holdout is ignored and the split is chronological."""
    dm = _datamodule(
        tmp_path, n_series=1, split_strategy="by_location", holdout_locations=["loc0"]
    )
    dm.setup()
    for split in (dm.data_train, dm.data_val, dm.data_test):
        assert len(split) > 0


def test_positional_by_location_split_is_unchanged_without_a_holdout(tmp_path: Path) -> None:
    """holdout_locations=null keeps the fraction-based positional behaviour."""
    dm = _datamodule(tmp_path, n_series=4, split_strategy="by_location")
    dm.setup()
    train, val, test = _loc_names(dm)
    assert (train, val, test) == ({"loc0", "loc1"}, {"loc2"}, {"loc3"})


def test_train_limit_keeps_the_last_train_windows_only(tmp_path: Path) -> None:
    """train_limit shrinks train to its most recent windows; val and test are untouched."""
    full = _datamodule(tmp_path)
    full.setup()
    limited = _datamodule(tmp_path, train_limit=0.5)
    limited.setup()
    assert list(limited.data_val.indices) == list(full.data_val.indices)
    assert list(limited.data_test.indices) == list(full.data_test.indices)
    kept, before = set(limited.data_train.indices), set(full.data_train.indices)
    assert kept < before
    assert len(kept) == pytest.approx(len(before) / 2, abs=len(full.hparams.csv_paths))
    # Within every series the dropped windows precede the kept ones.
    for pos in range(len(full.hparams.csv_paths)):
        block = set(limited.data_train.dataset.index.series_slice(pos))
        dropped, held = (before - kept) & block, kept & block
        if dropped and held:
            assert max(dropped) < min(held)


def test_train_limit_applies_to_by_location_train_series(tmp_path: Path) -> None:
    """Under by_location the limit trims each training series; test/val series are whole."""
    full = _datamodule(
        tmp_path, n_series=4, split_strategy="by_location", holdout_locations=["loc2"]
    )
    full.setup()
    limited = _datamodule(
        tmp_path,
        n_series=4,
        split_strategy="by_location",
        holdout_locations=["loc2"],
        train_limit=0.25,
    )
    limited.setup()
    assert len(limited.data_val) == len(full.data_val)
    assert len(limited.data_test) == len(full.data_test)
    assert 0 < len(limited.data_train) < len(full.data_train)
    assert len(limited.data_train) == pytest.approx(len(full.data_train) / 4, abs=2)


@pytest.mark.parametrize("bad", [0.0, 1.5, -0.1])
def test_train_limit_outside_unit_interval_is_rejected(tmp_path: Path, bad: float) -> None:
    """The limit is a fraction of the train windows, so it must lie in (0, 1]."""
    with pytest.raises(ValueError, match="train_limit"):
        _datamodule(tmp_path, train_limit=bad)


def test_val_and_test_limits_keep_evenly_spaced_windows(tmp_path: Path) -> None:
    """val/test limits thin each split evenly across the season; train is untouched."""
    full = _datamodule(tmp_path)
    full.setup()
    limited = _datamodule(tmp_path, val_limit=0.25, test_limit=0.5)
    limited.setup()
    assert list(limited.data_train.indices) == list(full.data_train.indices)
    for split, frac in (("val", 0.25), ("test", 0.5)):
        kept = list(getattr(limited, f"data_{split}").indices)
        before = list(getattr(full, f"data_{split}").indices)
        assert set(kept) < set(before)
        assert len(kept) == pytest.approx(len(before) * frac, abs=len(full.hparams.csv_paths))
        # Evenly spaced within a series: first and last kept windows span the split.
        for pos in range(len(full.hparams.csv_paths)):
            block = [
                i for i in before if i in set(full.data_train.dataset.index.series_slice(pos))
            ]
            sub = [i for i in kept if i in set(block)]
            if len(block) >= 4 and sub:
                assert sub[0] == block[0]
                assert sub[-1] >= block[len(block) // 2]


def test_val_limit_applies_under_by_location(tmp_path: Path) -> None:
    """Under by_location the val series is thinned; train and test stay whole."""
    full = _datamodule(
        tmp_path, n_series=4, split_strategy="by_location", holdout_locations=["loc2"]
    )
    full.setup()
    limited = _datamodule(
        tmp_path,
        n_series=4,
        split_strategy="by_location",
        holdout_locations=["loc2"],
        val_limit=0.5,
    )
    limited.setup()
    assert len(limited.data_train) == len(full.data_train)
    assert len(limited.data_test) == len(full.data_test)
    assert len(limited.data_val) == pytest.approx(len(full.data_val) / 2, abs=1)


@pytest.mark.parametrize("name", ["val_limit", "test_limit"])
def test_val_test_limits_outside_unit_interval_are_rejected(tmp_path: Path, name: str) -> None:
    """Like train_limit, the other two limits must lie in (0, 1]."""
    with pytest.raises(ValueError, match=name):
        _datamodule(tmp_path, **{name: 0.0})


# ── yield with the past harvest as an input (gt_base_crop_harvest) ───────────
def test_harvest_channel_set_contains_the_target_as_an_input() -> None:
    assert len(GT_BASE_CROP_HARVEST) == len(GT_BASE_CROP) + 1
    assert set(GT_BASE_CROP_HARVEST) == set(GT_BASE_CROP) | set(YIELD_TARGETS)
    assert tuple(sorted(GT_BASE_CROP_HARVEST)) == GT_BASE_CROP_HARVEST
    assert GT_BASE_CROP_HARVEST.index("mcFruitHar") == 11  # the model configs' target index


def test_yield_dataset_tags_every_window() -> None:
    """Each sample names its series and window start, for the per-window test dump."""
    ds = _yield_dataset(Path(tempfile.mkdtemp()))
    sample = ds[0]
    assert int(sample["series"]) == 0
    assert int(sample["start"]) == 0
    assert int(ds[1]["start"]) > 0


def test_yield_datamodule_with_past_harvest_as_input(tmp_path: Path) -> None:
    """With gt_base_crop_harvest the target is an input: 28 channels, nothing target-only."""
    dm = _yield_datamodule(tmp_path, channels="gt_base_crop_harvest")
    assert dm.n_channels == len(GT_BASE_CROP_HARVEST)
    assert dm.target_only == ()
    assert dm.target_indices == (GT_BASE_CROP_HARVEST.index("mcFruitHar"),)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == (4, len(GT_BASE_CROP_HARVEST), 8)
    assert batch["y"].shape == (4, 1, 1)
    assert batch["series"].shape == batch["start"].shape == (4,)
    # the lookback of the target channel is in x, and y is the mean of its future values
    ds = dm.data_train
    i = GT_BASE_CROP_HARVEST.index("mcFruitHar")
    sample = ds[0]
    series, start = int(sample["series"]), int(sample["start"])
    values = getattr(ds, "dataset", ds)._values[series]  # the split may be a Subset
    np.testing.assert_allclose(sample["x"].numpy()[i], values[start : start + 8, i])
    np.testing.assert_allclose(
        sample["y"].numpy()[0, 0], values[start + 8 : start + 12, i].mean(), rtol=1e-6
    )
