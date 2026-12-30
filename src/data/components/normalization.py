"""Fixed-bounds min-max normalization for GreenLight channels.

Bounds come from domain knowledge, **not** from the data, so there is no fitting
step, no state to persist, and no train/test leakage surface: training, evaluation
and inference all scale identically because the numbers live in code. The table is
carried over from our earlier greenhouse-modelling work.

An unregistered channel raises instead of silently defaulting to
``(0.0, 1.0)``: a silent default scales a channel wrongly and is very hard to notice
downstream.
"""

from collections.abc import Sequence

import numpy as np

# Physical (lo, hi) per channel, covering every channel set plus the yield target.
DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    # Indoor climate (targets)
    "tAir": (-20.0, 40.0),
    "vpAir": (0.0, 7300.0),
    "co2Air": (0.0, 5000.0),
    # Outdoor weather
    "iGlob": (0.0, 1200.0),
    "tOut": (-20.0, 40.0),
    "vpOut": (0.0, 7300.0),
    "co2Out": (0.0, 1000.0),
    "wind": (0.0, 45.0),
    "tSky": (-50.0, 30.0),
    "tSoOut": (-5.0, 35.0),
    # Derived weather / site
    "dayRadSum": (0.0, 30.0),
    "hElevation": (-10.0, 2000.0),
    "isDay": (0.0, 1.0),
    "isDaySmooth": (0.0, 1.0),
    "rParGhSun": (0.0, 600.0),
    # Heating
    "tPipe": (-10.0, 100.0),
    "tGroPipe": (-10.0, 100.0),
    # Controls (all normalised valve/screen/lamp positions)
    "uShScr": (0.0, 1.0),
    "uBlScr": (0.0, 1.0),
    "uRoof": (0.0, 1.0),
    "uLamp": (0.0, 1.0),
    "uIntLamp": (0.0, 1.0),
    "uExtCo2": (0.0, 1.0),
    # Crop model (GreenLight / Katzin 2021 tomato). Carbon pools in mg{CH2O} m**-2.
    # Upper bounds are the model's own cap where it has one, else the season maximum
    # observed in the reference run rounded up, so a longer or sunnier run still fits.
    "cBuf": (0.0, 20000.0),  # cBufMax; the reference run reaches it exactly
    "cLeaf": (0.0, 120000.0),  # laiMax / SLA; observed max 97_370
    "cStem": (0.0, 350000.0),  # observed max 307_153
    "cFruit": (0.0, 350000.0),  # observed max 286_351
    "tCanSum": (0.0, 8000.0),  # degC day; observed max 7_091
    # The yield target. A rate, so it is loaded and scaled like any other channel even
    # though it never enters the model as an input.
    "mcFruitHar": (0.0, 0.25),  # mg{CH2O} m**-2 s**-1; observed max 0.174
}


class ChannelNormalizer:
    """Stateless min-max scaler over a fixed channel order."""

    def __init__(
        self, channels: Sequence[str], bounds: dict[str, tuple[float, float]] | None = None
    ) -> None:
        """Build a normalizer for ``channels``.

        :param channels: Ordered channel names; defines the column axis.
        :param bounds: Optional bounds override, defaulting to :data:`DOMAIN_BOUNDS`.
        :raises KeyError: If any channel has no bounds entry.
        """
        table = bounds if bounds is not None else DOMAIN_BOUNDS
        missing = [c for c in channels if c not in table]
        if missing:
            raise KeyError(
                f"No normalization bounds for channel(s) {missing}. "
                "Add them to src/data/normalization.py::DOMAIN_BOUNDS — a channel "
                "without bounds would otherwise be scaled wrongly and silently."
            )
        self.channels = tuple(channels)
        self.lo = np.array([table[c][0] for c in self.channels], dtype=np.float32)
        self.hi = np.array([table[c][1] for c in self.channels], dtype=np.float32)
        # Guard against a degenerate span; such a channel maps to 0.0 everywhere.
        self.span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0).astype(np.float32)

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Scale physical values to roughly ``[0, 1]``.

        Values outside the domain bounds are **not** clipped, so out-of-range inputs
        stay visible rather than being silently saturated.

        :param data: Array whose last axis is the channel axis.
        :return: A new scaled float32 array.
        """
        return ((data - self.lo) / self.span).astype(np.float32)

    def inverse_transform(
        self, data: np.ndarray, channels: Sequence[str] | None = None
    ) -> np.ndarray:
        """Map scaled values back to physical units.

        :param data: Array whose last axis is the channel axis.
        :param channels: Channel subset the last axis corresponds to (e.g. targets
            only). Defaults to all channels.
        :return: A new float32 array in physical units.
        """
        if channels is None:
            lo, span = self.lo, self.span
        else:
            idx = [self.channels.index(c) for c in channels]
            lo, span = self.lo[idx], self.span[idx]
        return (data * span + lo).astype(np.float32)
