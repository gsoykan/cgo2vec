"""Sliding-window bookkeeping shared by every task dataset.

Windows are never materialised: only a flat index of ``(series, start)`` pairs is
built, and slices are taken on demand. That is what keeps a 13 GB corpus resident in
a few hundred MB.

Each series owns its own array, so a window can never straddle a series boundary —
the boundary safety is structural rather than a check.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    """Geometry of one sample.

    A window covers ``[s, s + lookback)`` as input and
    ``[s + lookback, s + lookback + horizon)`` as the future. ``label_len`` optionally
    extends the future slice *backwards* into the lookback, which Informer-style
    decoders expect as a teacher-forcing prefix.
    """

    lookback: int
    horizon: int
    label_len: int = 0
    stride: int = 1

    def __post_init__(self) -> None:
        """Reject geometries that cannot produce a valid sample."""
        if self.lookback < 1 or self.horizon < 1:
            raise ValueError(
                f"lookback and horizon must be >= 1, got {self.lookback}/{self.horizon}"
            )
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if not 0 <= self.label_len <= self.lookback:
            raise ValueError(
                f"label_len must be within [0, lookback]; got {self.label_len} > {self.lookback}"
            )

    @property
    def total(self) -> int:
        """Number of timesteps one window consumes."""
        return self.lookback + self.horizon

    def count(self, n_timesteps: int) -> int:
        """Number of windows a series of ``n_timesteps`` yields.

        :param n_timesteps: Length of the series.
        :return: Window count, 0 if the series is too short.
        """
        if n_timesteps < self.total:
            return 0
        return (n_timesteps - self.total) // self.stride + 1

    def count_predict(self, n_timesteps: int) -> int:
        """Window count when only the lookback is required (inference).

        :param n_timesteps: Length of the series.
        :return: Window count, 0 if the series is too short.
        """
        if n_timesteps < self.lookback:
            return 0
        return (n_timesteps - self.lookback) // self.stride + 1


class WindowIndex:
    """Flat index mapping a global sample id to ``(series, start)``."""

    def __init__(self, counts: list[int], stride: int = 1) -> None:
        """Build the index from per-series window counts.

        :param counts: Window count per series, in series order.
        :param stride: Step between consecutive window starts.
        """
        self.counts = list(counts)
        self.stride = stride
        # Cumulative boundaries let us resolve a global id with one searchsorted,
        # rather than scanning the series list per __getitem__.
        self._bounds = np.cumsum([0, *self.counts], dtype=np.int64)

    def __len__(self) -> int:
        """Total number of windows across all series."""
        return int(self._bounds[-1])

    def locate(self, index: int) -> tuple[int, int]:
        """Resolve a global sample id to its series and start offset.

        :param index: Global sample id in ``[0, len(self))``.
        :return: ``(series_idx, start)``.
        :raises IndexError: If the id is out of range.
        """
        total = len(self)
        if not -total <= index < total:
            raise IndexError(f"Sample index {index} out of range for {total} windows")
        if index < 0:
            index += total
        series = int(np.searchsorted(self._bounds, index, side="right") - 1)
        start = int(index - self._bounds[series]) * self.stride
        return series, start

    def series_slice(self, series: int) -> range:
        """Return the global id range belonging to one series.

        :param series: Series position.
        :return: The contiguous range of global ids for that series.
        """
        return range(int(self._bounds[series]), int(self._bounds[series + 1]))
