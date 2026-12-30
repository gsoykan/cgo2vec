"""Canonical channel sets for the GreenLight downstream tasks.

The channel tuple is the **ordering contract** of the whole data layer: it defines
the ``N`` axis of every tensor, the row order of the per-channel concept ids, and the
meaning of ``target_indices``. It is fixed here so the dataset, the mapping and the
model cannot disagree.

Three sets are provided:

- ``GT_BASE`` (22) — the standard modern-greenhouse baseline: 11 weather,
  3 targets, 6 controls, 2 common sensors. This is the default.
- ``SENSOR_CORE`` (18) — only directly measured quantities: ``GT_BASE`` without the
  derived weather channels (``isDay``, ``isDaySmooth``, ``dayRadSum``,
  ``rParGhSun``) and the static site altitude, plus the grow-pipe temperature.
  Useful as a stricter baseline, and as the set a real greenhouse can actually
  supply.
- ``GT_BASE_CROP_HARVEST`` (28) — ``GT_BASE_CROP`` plus the past harvest rate: the yield
  task's input set since 2026-10-23.
- ``GT_BASE_CROP`` (27) — ``GT_BASE`` plus the five crop-model states. The input set
  for the yield task, which has to see how much fruit is on the plant and not only
  the climate around it.

All are stored **sorted**, so a channel's index is reproducible from the name set
alone and does not depend on how the set was written down.

Names are the literal GreenLight column names, including the ``u*`` prefix on
controls, so a channel name is always directly greppable in the source CSV.
"""

# Forecast targets shared by both settings (temperature, humidity, CO2).
TARGETS: tuple[str, ...] = ("tAir", "vpAir", "co2Air")

# GT_BASE: standard modern greenhouse baseline.
GT_BASE: tuple[str, ...] = tuple(
    sorted(
        {
            # Weather (7 raw + 4 derived)
            "iGlob",
            "tOut",
            "vpOut",
            "co2Out",
            "wind",
            "tSky",
            "tSoOut",
            "hElevation",
            "isDay",
            "isDaySmooth",
            "dayRadSum",
            # Targets
            "tAir",
            "vpAir",
            "co2Air",
            # Controls
            "uShScr",
            "uBlScr",
            "uRoof",
            "uLamp",
            "uIntLamp",
            "uExtCo2",
            # Common sensors in modern Dutch greenhouses
            "tPipe",
            "rParGhSun",
        }
    )
)

# Directly measured quantities only: GT_BASE without the derived weather channels
# and the static site altitude, plus the grow-pipe temperature.
SENSOR_CORE: tuple[str, ...] = tuple(
    sorted(
        set(GT_BASE) - {"hElevation", "isDay", "isDaySmooth", "dayRadSum", "rParGhSun"}
        | {"tGroPipe"}
    )
)

# GreenLight crop-model states: the carbohydrate buffer, the three dry-matter pools and
# the canopy temperature sum that drives development. All mg{CH2O} m**-2 except tCanSum,
# which is degC day.
CROP_STATE: tuple[str, ...] = tuple(sorted({"cBuf", "cLeaf", "cStem", "cFruit", "tCanSum"}))

# The yield task's input set. Sorted like the others, so a channel's index is reproducible
# from the name set alone.
GT_BASE_CROP: tuple[str, ...] = tuple(sorted(set(GT_BASE) | set(CROP_STATE)))

# The yield task's target: the fruit harvest rate.
YIELD_TARGETS: tuple[str, ...] = ("mcFruitHar",)

# The yield task's input set since 2026-10-23: the crop states plus the **past harvest
# rate**, as in the standard yield-forecasting setup (past yield is the dominant
# predictor; without it the models could not even match persistence). The target is then
# an ordinary channel: in the lookback as an input, over the horizon as the answer. With
# ``gt_base_crop`` the datamodule still loads the target alongside the inputs and keeps it
# out of ``x`` (the crop-state-only ablation); see :class:`GreenLightDataModule`.
GT_BASE_CROP_HARVEST: tuple[str, ...] = tuple(sorted(set(GT_BASE_CROP) | set(YIELD_TARGETS)))

CHANNEL_SETS: dict[str, tuple[str, ...]] = {
    "gt_base": GT_BASE,
    "sensor_core": SENSOR_CORE,
    "gt_base_crop": GT_BASE_CROP,
    "gt_base_crop_harvest": GT_BASE_CROP_HARVEST,
}


def resolve_channels(channels: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Resolve a channel-set name or an explicit list into an ordered channel tuple.

    :param channels: A key of :data:`CHANNEL_SETS`, or an explicit sequence of column
        names (used as given, so the caller controls the order).
    :return: The ordered channel names.
    :raises KeyError: If a named set is unknown.
    """
    if isinstance(channels, str):
        if channels not in CHANNEL_SETS:
            raise KeyError(f"Unknown channel set {channels!r}; known: {sorted(CHANNEL_SETS)}")
        return CHANNEL_SETS[channels]
    return tuple(channels)


def target_indices(
    channels: tuple[str, ...], targets: tuple[str, ...] = TARGETS
) -> tuple[int, ...]:
    """Return the positions of ``targets`` within ``channels``.

    :param channels: The ordered channel names.
    :param targets: The target channel names.
    :return: One index per target, in the order given.
    :raises ValueError: If a target is not among the channels.
    """
    missing = [t for t in targets if t not in channels]
    if missing:
        raise ValueError(f"Target(s) {missing} are not in the channel set {list(channels)}")
    return tuple(channels.index(t) for t in targets)
