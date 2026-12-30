"""Task datasets over windowed GreenLight series.

All tensors are **channel-first** (``N`` before time), matching the variate-token view
the CGO2Vec conditioning schema assumes: one token per variate, each carrying its own
ontology prior.

Windows are sliced on demand from per-series float32 arrays via
:class:`~src.data.windowing.WindowIndex`, so memory stays proportional to the corpus
rather than to the number of windows.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.components.loader import Series, time_features
from src.data.components.normalization import ChannelNormalizer
from src.data.components.windowing import WindowIndex, WindowSpec

# Missing-data patterns for the imputation task.
MISSING_PATTERNS = ("point", "block", "channel", "loco")

# How the imputation task fills the entries it hides before handing `x` to the model.
FILL_MODES = ("zero", "interp")

# Horizon reductions for the yield task.
AGGREGATIONS = ("mean", "sum")


class SeriesWindowDataset(Dataset):
    """Shared windowing machinery; subclasses define what a sample contains."""

    def __init__(
        self,
        series: Sequence[Series],
        channels: tuple[str, ...],
        spec: WindowSpec,
        normalizer: ChannelNormalizer | None = None,
        with_time_features: bool = True,
        predict_mode: bool = False,
        n_inputs: int | None = None,
    ) -> None:
        """Build the window index over already-loaded series.

        :param series: Loaded simulation runs, all sharing the channel order.
        :param channels: Ordered channel names.
        :param spec: Window geometry.
        :param normalizer: Scaler applied once per series; defaults to a fresh
            :class:`ChannelNormalizer` over ``channels``.
        :param with_time_features: Whether to emit cyclic calendar features.
        :param predict_mode: Count windows needing only the lookback, for inference.
        :param n_inputs: How many leading channels are model inputs. Channels past this
            index are **targets only**: loaded and scaled alongside the inputs so they
            share the window geometry and the normalizer, but never sliced into ``x``.
            Defaults to all channels, which is what the tasks whose targets are also
            inputs (forecast, imputation) want.
        """
        if not series:
            raise ValueError("At least one series is required")
        self.channels = tuple(channels)
        self.n_inputs = len(self.channels) if n_inputs is None else n_inputs
        if not 0 < self.n_inputs <= len(self.channels):
            raise ValueError(f"n_inputs must be in (0, {len(self.channels)}], got {self.n_inputs}")
        self.spec = spec
        self.normalizer = normalizer or ChannelNormalizer(self.channels)
        self.with_time_features = with_time_features
        self.predict_mode = predict_mode

        self.series_names = [s.name for s in series]
        self.dt_seconds = series[0].dt_seconds
        # Normalise once per series, not per window.
        self._values = [self.normalizer.transform(s.values) for s in series]
        # `Series.timestamps` raises when the start date is unknown, so a wrong
        # seasonal phase cannot slip through unnoticed.
        self._times = [time_features(s.timestamps) for s in series] if with_time_features else None

        counter = spec.count_predict if predict_mode else spec.count
        self.window_counts = [counter(len(s)) for s in series]
        self.index = WindowIndex(self.window_counts, stride=spec.stride)

    def __len__(self) -> int:
        """Total number of windows."""
        return len(self.index)

    def _bounds(self, idx: int) -> tuple[int, int, int, int]:
        """Resolve a sample id to ``(series, start, lookback_end, horizon_end)``."""
        series, start = self.index.locate(idx)
        lo_end = start + self.spec.lookback
        return series, start, lo_end, lo_end + self.spec.horizon

    def _inputs(self, series: int, start: int, lo_end: int) -> torch.Tensor:
        """Return the lookback window's **input** channels as ``(n_inputs, L)``.

        Target-only channels live past ``n_inputs`` and are dropped here, which is the
        single place that keeps a task's answer out of its own input.
        """
        window = self._values[series][start:lo_end, : self.n_inputs]
        return torch.from_numpy(np.ascontiguousarray(window.T))

    def _time_slices(
        self, series: int, start: int, lo_end: int, hi_end: int
    ) -> dict[str, torch.Tensor]:
        """Return the time-feature slices for a window, if enabled."""
        if self._times is None:
            return {}
        feats = self._times[series]
        out = {"x_time": torch.from_numpy(np.ascontiguousarray(feats[start:lo_end]))}
        if not self.predict_mode:
            out["y_time"] = torch.from_numpy(np.ascontiguousarray(feats[lo_end:hi_end]))
        return out


class ForecastDataset(SeriesWindowDataset):
    """Predict the next ``horizon`` steps of the target channels.

    Sample keys: ``x`` ``(N, L)``, ``y`` ``(M, H + label_len)``, and — when time
    features are enabled — ``x_time`` ``(L, F)`` and ``y_time`` ``(H, F)``.

    With ``label_len > 0`` the target slice starts *before* the horizon, giving an
    Informer-style teacher-forcing prefix. That makes
    ``y[:, :label_len] == x[target_idx, -label_len:]`` hold by construction, which the
    inference path relies on when it has no ground truth to build a decoder input from.
    """

    def __init__(self, *args, target_indices: Sequence[int], **kwargs) -> None:
        """See :class:`SeriesWindowDataset`; ``target_indices`` selects the outputs."""
        super().__init__(*args, **kwargs)
        self.target_indices = list(target_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one forecasting window."""
        series, start, lo_end, hi_end = self._bounds(idx)
        values = self._values[series]

        sample = {"x": self._inputs(series, start, lo_end)}
        if not self.predict_mode:
            r_begin = lo_end - self.spec.label_len
            future = values[r_begin:hi_end][:, self.target_indices]
            sample["y"] = torch.from_numpy(np.ascontiguousarray(future.T))
        sample.update(self._time_slices(series, start, lo_end, hi_end))
        return sample


class ImputationDataset(SeriesWindowDataset):
    """Reconstruct values hidden from the lookback window.

    Sample keys: ``x`` ``(N, L)`` with masked entries zeroed, ``mask`` ``(N, L)`` bool
    where ``True`` means observed, ``y`` ``(N, L)`` the unmasked truth, plus ``x_time``.

    Missingness is drawn from a generator seeded by ``(seed, index)``, so a window's
    mask is identical across epochs, workers and machines. Seeding per sample matters:
    dataloader workers inherit RNG state, so an unseeded draw would repeat the same
    masks across workers. It also means every arm of a naive-versus-aware comparison
    solves exactly the same problem, which is what makes that comparison controlled.

    **Training masks can additionally be resampled per epoch** without touching that
    guarantee: :meth:`set_resample_indices` marks the window ids whose masks may vary
    (the datamodule passes the train split's), and :meth:`set_epoch` folds the current
    epoch into the seed for those windows only. Everything outside the marked set keeps
    the ``(seed, index)`` draw byte-for-byte, so eval masks — and therefore the classical
    bars measured on them — stay comparable across runs with or without resampling.
    Under ``loco`` the resampled windows also rotate which channel is hidden, since the
    pattern draws nothing from the generator.

    Which pattern is used decides what the task can measure. ``point`` and short
    ``block`` gaps are solved by linear interpolation over smooth, densely sampled
    channels, so nothing that depends on knowing *which channel* this is can show up
    there. ``channel`` and ``loco`` remove a variate outright: interpolation is
    undefined and the only route is the other channels.
    """

    def __init__(
        self,
        *args,
        missing_rate: float = 0.2,
        missing_pattern: str = "point",
        block_len: int = 12,
        always_observed: Sequence[str] = (),
        seed: int = 42,
        fill: str = "zero",
        **kwargs,
    ) -> None:
        """See :class:`SeriesWindowDataset` plus the missingness controls.

        :param missing_rate: Fraction of the **droppable** entries (or channels, or
            block coverage) to hide. Measured against the droppable set rather than all
            channels, so ``always_observed`` does not silently change what a rate means.
            Unused by ``loco``, which hides exactly one channel.
        :param missing_pattern: ``point`` (independent entries), ``block`` (contiguous
            gaps, like a sensor dropping out), ``channel`` (whole channels gone for the
            window) or ``loco`` (leave-one-channel-out: exactly one droppable channel,
            cycled deterministically by window index).
        :param block_len: Gap length for the ``block`` pattern.
        :param always_observed: Channels that are never hidden and therefore never
            scored. For greenhouse control setpoints this is the honest setting: a
            climate computer logs its own decisions, so they are not missing data, and
            reconstructing them is control-policy inference rather than imputation.
        :param seed: Base seed; combined with the sample index.
        :param fill: What the hidden entries of ``x`` carry. ``zero`` is the upstream
            Time-Series-Library convention. ``interp`` gives the model the same
            information diet as the classical bar's ridge: two-sided linear
            interpolation per channel, and the train diurnal mean where a channel is
            hidden outright — the exact substitution ``scripts/imputation_baselines.py``
            makes for the ridge's regressors. Requires :meth:`fit_diurnal` (or
            :meth:`adopt_diurnal`) before the first sample is drawn.
        :raises ValueError: On an out-of-range rate, an unknown pattern or fill mode, an
            unknown channel name, or an ``always_observed`` set that leaves nothing to
            hide.
        """
        super().__init__(*args, **kwargs)
        if not 0.0 <= missing_rate < 1.0:
            raise ValueError(f"missing_rate must be in [0, 1), got {missing_rate}")
        if missing_pattern not in MISSING_PATTERNS:
            raise ValueError(
                f"missing_pattern must be one of {MISSING_PATTERNS}, got {missing_pattern!r}"
            )
        if fill not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}, got {fill!r}")
        if fill == "interp" and self._times is None:
            raise ValueError(
                "fill='interp' needs the time-of-day bin for its diurnal fallback, so "
                "with_time_features must be enabled."
            )
        inputs = self.channels[: self.n_inputs]
        unknown = [c for c in always_observed if c not in inputs]
        if unknown:
            raise ValueError(
                f"always_observed channel(s) {unknown} are not inputs: {list(inputs)}"
            )
        self.missing_rate = missing_rate
        self.missing_pattern = missing_pattern
        self.block_len = block_len
        self.always_observed = tuple(always_observed)
        self.seed = seed
        self.fill = fill

        # Per-epoch mask resampling, off until the datamodule marks the train windows.
        self._epoch = 0
        self._resample: np.ndarray | None = None
        # Train diurnal table for fill='interp', (n_inputs, bins); fit lazily because the
        # train indices are only known after the datamodule builds its splits.
        self._diurnal: np.ndarray | None = None
        self._diurnal_bins = max(1, round(86400 / self.dt_seconds))

        # Positions that may be hidden, in channel order. Everything downstream is
        # expressed over this subset, so the rate means the same thing either way.
        self.droppable = np.array(
            [i for i, c in enumerate(inputs) if c not in self.always_observed], dtype=np.int64
        )
        if self.droppable.size == 0:
            raise ValueError(
                "always_observed covers every input channel, so nothing can ever be "
                "hidden and the masked loss would have no entries to score."
            )

    # ── per-epoch resampling ─────────────────────────────────────────────────
    def set_resample_indices(self, indices: Sequence[int]) -> None:
        """Mark the window ids whose masks are re-drawn each epoch.

        The datamodule passes the **train** split's indices and nothing else, so eval
        masks keep the frozen ``(seed, index)`` draw that every classical bar was
        measured on. Kept as a boolean lookup because ``_mask`` runs per sample.

        :param indices: Window ids into this dataset (a chronological split's train
            subset, or ``range(len(ds))`` for a dataset that is entirely train).
        """
        table = np.zeros(len(self), dtype=bool)
        table[np.asarray(list(indices), dtype=np.int64)] = True
        self._resample = table

    def set_epoch(self, epoch: int) -> None:
        """Advance the mask seed for the windows marked by :meth:`set_resample_indices`.

        A no-op for every other window. Called from the training loop at each epoch
        start; workers pick the value up because the dataloader re-materialises its
        workers per epoch (``persistent_workers`` must stay off for resampling).

        :param epoch: Current training epoch.
        """
        self._epoch = int(epoch)

    # ── diurnal table for fill='interp' ──────────────────────────────────────
    def fit_diurnal(self, indices: Sequence[int]) -> None:
        """Fit the per-channel time-of-day mean over the given (train) windows.

        Mirrors ``scripts/imputation_baselines.py``: means over the untouched truth of
        the train windows, binned by time of day, with the train mean where a bin is
        empty. Fit on windows rather than raw rows so overlapping windows weigh in
        exactly as they do for the bar.

        :param indices: Train window ids.
        """
        n = self.n_inputs
        bins = self._diurnal_bins
        sums = np.zeros((n, bins))
        counts = np.zeros(bins, dtype=np.int64)
        total = np.zeros(n)
        seen = 0
        for idx in indices:
            series, start, lo_end, _ = self._bounds(int(idx))
            truth = self._values[series][start:lo_end, :n]  # (L, N)
            tod = self._tod(series, start, lo_end)
            np.add.at(sums, (slice(None), tod), truth.T)
            np.add.at(counts, tod, 1)
            total += truth.sum(axis=0)
            seen += truth.shape[0]
        mean = total / max(seen, 1)
        self._diurnal = np.where(counts > 0, sums / np.maximum(counts, 1), mean[:, None]).astype(
            np.float32
        )

    def adopt_diurnal(self, table: np.ndarray) -> None:
        """Take another dataset's fitted diurnal table (a held-out split adopting train's).

        :param table: ``(n_inputs, bins)`` time-of-day means.
        :raises ValueError: On a shape mismatch.
        """
        expected = (self.n_inputs, self._diurnal_bins)
        if tuple(table.shape) != expected:
            raise ValueError(f"diurnal table must be {expected}, got {tuple(table.shape)}")
        self._diurnal = np.asarray(table, dtype=np.float32)

    def _tod(self, series: int, start: int, lo_end: int) -> np.ndarray:
        """Time-of-day bin per step, recovered from the cyclic features.

        The same recovery ``scripts/imputation_baselines.py`` uses, so the fill's
        diurnal fallback and the bar's cannot drift apart: ``time_features`` puts
        ``[sin(tod), cos(tod)]`` first.
        """
        feats = self._times[series][start:lo_end]
        angle = np.arctan2(feats[:, 0], feats[:, 1]) % (2 * np.pi)
        return (
            np.round(angle / (2 * np.pi) * self._diurnal_bins).astype(np.int64)
            % self._diurnal_bins
        )

    def _fill_interp(
        self, truth: np.ndarray, observed: np.ndarray, series: int, start: int, lo_end: int
    ) -> np.ndarray:
        """Interp-fill one window, diurnal-mean where a channel is hidden outright.

        Semantics match :func:`scripts.imputation_baselines.fill_interp` plus its
        diurnal substitution for all-hidden regressors: two-sided linear interpolation
        with held endpoints, so the model's information diet equals the ridge's.
        """
        if self._diurnal is None:
            raise RuntimeError(
                "fill='interp' needs the train diurnal table: the datamodule must call "
                "fit_diurnal(train_indices) (or adopt_diurnal) before sampling."
            )
        out = truth.copy()
        t = np.arange(truth.shape[1])
        tod: np.ndarray | None = None
        for c in range(truth.shape[0]):
            o = observed[c]
            if o.all():
                continue
            if o.any():
                out[c] = np.interp(t, t[o], truth[c][o])
            else:
                if tod is None:
                    tod = self._tod(series, start, lo_end)
                out[c] = self._diurnal[c][tod]
        return out

    def _n_gaps(self, n_rows: int, length: int) -> int:
        """Gap count whose expected coverage is ``missing_rate``, corrected for overlap.

        A gap starting anywhere in ``[-block_len + 1, length - 1]`` covers a given cell
        with probability ``block_len / (n_rows * (length + block_len - 1))``, so with
        ``k`` independent gaps the hidden fraction is ``1 - (1 - p) ** k``. Solving that
        for ``k`` is what keeps the realised rate on the nominal one; drawing
        ``rate * n_rows * length / block_len`` gaps instead ignores overlap and lands
        low, increasingly so as the gaps get longer or the rate rises.
        """
        p = self.block_len / (n_rows * (length + self.block_len - 1))
        if p >= 1.0:
            return 1
        return max(1, round(np.log1p(-self.missing_rate) / np.log1p(-p)))

    def _mask(self, idx: int, n_channels: int, length: int) -> np.ndarray:
        """Build the observed-mask for one window (True = observed)."""
        # Only windows the datamodule marked as train fold the epoch into the seed; the
        # 2-tuple is kept verbatim for everything else so eval masks never move.
        resample = self._resample is not None and self._resample[idx] and self._epoch > 0
        rng = np.random.default_rng(
            (self.seed, idx, self._epoch) if resample else (self.seed, idx)
        )
        observed = np.ones((n_channels, length), dtype=bool)
        rows = self.droppable
        n_rows = rows.size

        if self.missing_pattern == "point":
            observed[rows] &= rng.random((n_rows, length)) >= self.missing_rate
        elif self.missing_pattern == "channel":
            observed[rows[rng.random(n_rows) < self.missing_rate]] = False
        elif self.missing_pattern == "loco":
            # Exactly one channel, cycled by index rather than drawn, so every droppable
            # channel gets the same number of windows and the per-channel table is
            # balanced by construction instead of by luck. loco draws nothing from the
            # generator, so resampling rotates the hidden channel by epoch instead —
            # otherwise a training window would show the model the same hidden channel
            # forever and per-epoch reseeding would change nothing.
            shift = self._epoch if resample else 0
            observed[rows[(idx + shift) % n_rows]] = False
        else:  # block
            n_gaps = self._n_gaps(n_rows, length)
            picked = rows[rng.integers(0, n_rows, size=n_gaps)]
            # Starts run off both ends of the window. Confining them to
            # [0, length - block_len] makes an edge cell 10 to 80 times less likely to
            # be hidden than a central one, which quietly excludes the hard case: a gap
            # with only one observed neighbour, needing extrapolation not interpolation.
            starts = rng.integers(-self.block_len + 1, length, size=n_gaps)
            for row, start in zip(picked, starts, strict=True):
                observed[row, max(0, start) : start + self.block_len] = False
        return observed

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one imputation window."""
        series, start, lo_end, hi_end = self._bounds(idx)
        truth = np.ascontiguousarray(
            self._values[series][start:lo_end, : self.n_inputs].T
        )  # (N_in, L)
        observed = self._mask(idx, truth.shape[0], truth.shape[1])

        if self.fill == "interp":
            x = self._fill_interp(truth, observed, series, start, lo_end)
        else:
            x = np.where(observed, truth, 0.0)
        sample = {
            "x": torch.from_numpy(x.astype(np.float32)),
            "mask": torch.from_numpy(observed),
            "y": torch.from_numpy(truth),
        }
        sample.update(self._time_slices(series, start, lo_end, hi_end))
        return sample


class YieldDataset(SeriesWindowDataset):
    """Predict an aggregate of the target channels over the horizon.

    Sample keys: ``x`` ``(N_in, L)``, ``y`` ``(M, 1)``, plus ``x_time`` / ``y_time`` when
    time features are enabled.

    The horizon collapses to a single number per target, so the backbone's ``horizon`` is 1
    while the datamodule's is the span being aggregated. That keeps the ``(B, M, H)``
    contract the forecasting backbones and metrics already speak, which is why this task
    needs no model-side code at all.

    ``mean`` is the default aggregation because a mean of normalised values inverts exactly
    through :class:`ChannelNormalizer` (``mean_norm * span + lo == mean_phys``), so the
    epoch-end physical-unit metrics stay correct with no special casing. A sum only does
    when the channel's lower bound is zero. Cumulative yield is the mean times
    ``horizon * dt_seconds``.

    The target channel is **not** among the inputs: it sits past ``n_inputs`` and
    :meth:`SeriesWindowDataset._inputs` drops it from ``x``.
    """

    def __init__(
        self,
        *args,
        target_indices: Sequence[int],
        aggregate: str = "mean",
        **kwargs,
    ) -> None:
        """See :class:`SeriesWindowDataset` plus the aggregation controls.

        :param target_indices: Positions of the target channels within ``channels``.
        :param aggregate: How the horizon collapses, ``mean`` or ``sum``.
        :raises ValueError: If ``aggregate`` is not a known reduction.
        """
        super().__init__(*args, **kwargs)
        if aggregate not in AGGREGATIONS:
            raise ValueError(f"aggregate must be one of {AGGREGATIONS}, got {aggregate!r}")
        self.target_indices = list(target_indices)
        self.aggregate = aggregate

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one yield window."""
        series, start, lo_end, hi_end = self._bounds(idx)

        sample = {
            "x": self._inputs(series, start, lo_end),
            # Where the window sits, for the per-window test dump (persistence, crop stage).
            "series": torch.tensor(series),
            "start": torch.tensor(start),
        }
        if not self.predict_mode:
            future = self._values[series][lo_end:hi_end][:, self.target_indices]  # (H, M)
            agg = future.mean(axis=0) if self.aggregate == "mean" else future.sum(axis=0)
            # (M, 1): a degenerate horizon, so the (B, M, H) contract still holds.
            sample["y"] = torch.from_numpy(np.ascontiguousarray(agg[:, None]))
        sample.update(self._time_slices(series, start, lo_end, hi_end))
        return sample
