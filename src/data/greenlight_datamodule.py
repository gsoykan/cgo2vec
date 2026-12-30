"""LightningDataModule for the GreenLight downstream tasks.

Responsibilities are deliberately narrow: load the series, choose a split policy, and
hand out dataloaders. Everything else lives in :mod:`src.data.components` — windowing
in ``datasets``, scaling in ``normalization``, concept ids in ``mapping``.

A target need not be one of the input channels. ``targets`` entries missing from
``channels`` become **target-only** channels: loaded, scaled and windowed with the rest,
but sliced out of ``x``. That is what lets the yield task predict a variable the model
never sees, using the same windowing and the same backbones as forecasting.

Per-channel concept ids are exposed as a **datamodule attribute**, not as a batch
entry: they are static for a run, so shipping them in every batch would be pure
overhead. The LightningModule reads them in its own ``setup()`` via
``self.trainer.datamodule`` (Lightning calls the datamodule's ``setup()`` first).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from lightning import LightningDataModule
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.components.channels import TARGETS, resolve_channels, target_indices
from src.data.components.datasets import (
    ForecastDataset,
    ImputationDataset,
    SeriesWindowDataset,
    YieldDataset,
)
from src.data.components.loader import N_TIME_FEATURES, load_series
from src.data.components.mapping import ROLES, resolve_concept_ids
from src.data.components.normalization import ChannelNormalizer
from src.data.components.windowing import WindowSpec
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

SPLIT_STRATEGIES = ("chronological", "by_location")
TASKS = ("forecast", "imputation", "yield")


class GreenLightDataModule(LightningDataModule):
    """Windowed GreenLight simulation data for forecasting or imputation."""

    def __init__(
        self,
        csv_paths: list[str],
        channels: str | list[str] = "gt_base",
        targets: list[str] | None = None,
        task: str = "forecast",
        lookback: int = 192,
        horizon: int = 96,
        label_len: int = 0,
        stride: int = 1,
        split_strategy: str = "chronological",
        holdout_locations: list[str] | None = None,
        val_locations: list[str] | None = None,
        train_fraction: float = 0.70,
        val_fraction: float = 0.15,
        train_limit: float | None = None,
        val_limit: float | None = None,
        test_limit: float | None = None,
        purge_gap: int | None = None,
        time_step_minutes: int | None = None,
        with_time_features: bool = True,
        start_date: str | None = None,
        missing_rate: float = 0.2,
        missing_pattern: str = "point",
        block_len: int = 12,
        fill: str = "zero",
        resample_train_masks: bool = False,
        always_observed: list[str] | None = None,
        scored_channels: list[str] | None = None,
        yield_aggregate: str = "mean",
        mapping_path: str | None = None,
        registry_path: str | None = None,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        seed: int = 42,
    ) -> None:
        """See ``configs/data/greenlight*.yaml`` for the meaning of each field."""
        super().__init__()
        self.save_hyperparameters(logger=False)
        # OmegaConf containers do not survive `torch.load(weights_only=True)`, so
        # store plain Python in hparams.
        for key, value in list(self.hparams.items()):
            if isinstance(value, DictConfig | ListConfig):
                self.hparams[key] = OmegaConf.to_container(value, resolve=True)

        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if split_strategy not in SPLIT_STRATEGIES:
            raise ValueError(
                f"split_strategy must be one of {SPLIT_STRATEGIES}, got {split_strategy!r}"
            )
        for name, limit in (("train", train_limit), ("val", val_limit), ("test", test_limit)):
            if limit is not None and not 0 < limit <= 1:
                raise ValueError(f"{name}_limit must be in (0, 1] or null, got {limit!r}")

        self.channels = resolve_channels(channels)
        self.targets = tuple(targets) if targets else TARGETS
        # A target that is not among the inputs is loaded and scaled alongside them but kept
        # out of `x`, so a task whose answer is a separate variable (yield) cannot read it
        # off its own input. Appended rather than sorted in, so introducing one never shifts
        # an input channel's index and the model configs stay valid.
        self.target_only = tuple(t for t in self.targets if t not in self.channels)
        self.all_channels = self.channels + self.target_only
        self.spec = WindowSpec(
            lookback=lookback, horizon=horizon, label_len=label_len, stride=stride
        )
        self.normalizer = ChannelNormalizer(self.all_channels)

        self.data_train: Dataset | None = None
        self.data_val: Dataset | None = None
        self.data_test: Dataset | None = None
        self.data_predict: Dataset | None = None
        self._concept_ids: torch.Tensor | None = None
        self._dt_seconds: float | None = None
        self.batch_size_per_device = batch_size

    # ── metadata for the model ────────────────────────────────────────────────
    @property
    def n_channels(self) -> int:
        """Number of **input** variates, i.e. the ``N`` axis the model sees.

        Excludes target-only channels, so it stays the right value for
        ``model.net.num_channels`` and for the width of :attr:`concept_ids`.
        """
        return len(self.channels)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Ordered channel names; the ordering contract.

        Inputs first, then any target-only channels. Equals the input channels for every
        task whose targets are also inputs, so :attr:`target_indices` keeps indexing into
        this tuple regardless of the task.
        """
        return self.all_channels

    @property
    def target_indices(self) -> tuple[int, ...]:
        """Positions of the target channels within :attr:`channel_names`."""
        return target_indices(self.all_channels, self.targets)

    @property
    def n_roles(self) -> int:
        """Number of concept roles per channel, see ``mapping.ROLES``."""
        return len(ROLES)

    @property
    def concept_ids(self) -> torch.Tensor:
        """``(N, n_roles)`` int64 canonical entity ids, ``-1`` where unmapped.

        :raises RuntimeError: If no mapping was configured.
        """
        if self._concept_ids is None:
            raise RuntimeError(
                "concept_ids is unavailable: set mapping_path and registry_path to enable "
                "the ontology-aware variant (the naive baseline does not need them)."
            )
        return self._concept_ids

    @property
    def scored_channels(self) -> tuple[str, ...] | None:
        """Channels the imputation headline metric averages over, or ``None`` for all.

        Lives here rather than on the model so that the channel set, what may be hidden
        and what is scored are decided in one place and cannot drift apart. Channels left
        out are still reconstructed and still reported individually — they are only kept
        out of the aggregate, because a channel that is constant over the run, or an
        exact algebraic function of its siblings, is a free win that no model comparison
        can resolve.
        """
        scored = self.hparams.scored_channels
        return tuple(scored) if scored else None

    @property
    def has_concept_ids(self) -> bool:
        """Whether concept ids were resolved, i.e. the ontology-aware variant is available."""
        return self._concept_ids is not None

    @property
    def dt_seconds(self) -> float:
        """Sampling interval of the loaded series.

        :raises RuntimeError: Before ``setup()``.
        """
        if self._dt_seconds is None:
            raise RuntimeError("dt_seconds is only known after setup()")
        return self._dt_seconds

    @property
    def n_time_features(self) -> int:
        """Width of the time-feature axis (0 when disabled)."""
        return N_TIME_FEATURES if self.hparams.with_time_features else 0

    # ── setup ─────────────────────────────────────────────────────────────────
    def setup(self, stage: str | None = None) -> None:
        """Load series, resolve concept ids, and build the splits.

        :param stage: Lightning stage; splits are built once regardless.
        """
        if self.trainer is not None:
            world = self.trainer.world_size
            if self.hparams.batch_size % world != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the "
                    f"number of devices ({world})."
                )
            self.batch_size_per_device = self.hparams.batch_size // world

        if self.data_train is not None:
            return

        if self._concept_ids is None and self.hparams.mapping_path and self.hparams.registry_path:
            ids, _ = resolve_concept_ids(
                self.channels, self.hparams.mapping_path, self.hparams.registry_path
            )
            self._concept_ids = torch.from_numpy(ids)

        series = self._load_series()
        self._dt_seconds = series[0].dt_seconds

        if self.hparams.split_strategy == "by_location":
            self._split_by_location(series)
        else:
            self._split_chronological(series)

        self.data_predict = self._make_dataset(series, predict_mode=True)
        if self.hparams.task == "imputation" and self.hparams.fill == "interp":
            train_inner = (
                self.data_train.dataset if isinstance(self.data_train, Subset) else self.data_train
            )
            self.data_predict.adopt_diurnal(train_inner._diurnal)
        log.info(
            f"Splits — train {len(self.data_train)}, val {len(self.data_val)}, "
            f"test {len(self.data_test)} windows "
            f"({self.n_channels} channels, {self.hparams.task})"
        )

    def _load_series(self) -> list:
        """Load every configured CSV, in parallel when there are several."""
        paths = [str(p) for p in self.hparams.csv_paths]
        log.info(f"Loading {len(paths)} simulation series ({self.n_channels} channels)...")

        def _one(path: str):
            return load_series(
                path,
                self.all_channels,
                self.hparams.time_step_minutes,
                start_date=self.hparams.start_date,
            )

        if len(paths) == 1:
            return [_one(paths[0])]
        with ThreadPoolExecutor(max_workers=min(len(paths), 8)) as pool:
            return list(pool.map(_one, paths))

    def _make_dataset(self, series: list, predict_mode: bool = False) -> SeriesWindowDataset:
        """Instantiate the task dataset over ``series``."""
        common = {
            "series": series,
            "channels": self.all_channels,
            "spec": self.spec,
            "normalizer": self.normalizer,
            "with_time_features": self.hparams.with_time_features,
            "predict_mode": predict_mode,
            "n_inputs": len(self.channels),
        }
        if self.hparams.task == "yield":
            return YieldDataset(
                **common,
                target_indices=self.target_indices,
                aggregate=self.hparams.yield_aggregate,
            )
        if self.hparams.task == "imputation":
            return ImputationDataset(
                **common,
                missing_rate=self.hparams.missing_rate,
                missing_pattern=self.hparams.missing_pattern,
                block_len=self.hparams.block_len,
                always_observed=tuple(self.hparams.always_observed or ()),
                seed=self.hparams.seed,
                fill=self.hparams.fill,
            )
        return ForecastDataset(**common, target_indices=self.target_indices)

    # ── split policies ────────────────────────────────────────────────────────
    @property
    def _purge(self) -> int:
        """Windows dropped at each split boundary to prevent target/input overlap."""
        if self.hparams.purge_gap is not None:
            return int(self.hparams.purge_gap)
        # A train window's horizon reaches lookback+horizon steps past its start, so
        # dropping that many windows stops it touching the next split's inputs.
        return -(-self.spec.total // self.spec.stride)

    def _limit(self, block, split: str) -> list[int]:
        """One series' windows of ``split``, cut to ``<split>_limit`` (None = all).

        Train keeps the **last** fraction: the windows nearest validation, so a smaller
        limit means less history rather than a different season. Val and test keep an
        **evenly spaced** fraction, so a cut validation set still spans the whole season
        instead of its tail.
        """
        block = list(block)
        limit = self.hparams[f"{split}_limit"]
        if limit is None or not block:
            return block
        n = len(block)
        keep = max(1, round(limit * n))
        if keep >= n:
            return block
        log.info(f"{split}_limit={limit}: keeping {keep} of {n} {split} windows")
        if split == "train":
            return block[-keep:]
        return [block[(i * n) // keep] for i in range(keep)]

    def _limit_splits(self, ds) -> dict[str, list[int]]:
        """Per-split limited window indices over every series of one dataset."""
        return {
            split: [
                i
                for pos in range(len(ds.window_counts))
                for i in self._limit(ds.index.series_slice(pos), split)
            ]
            for split in ("train", "val", "test")
        }

    def _split_chronological(self, series: list) -> None:
        """Split each series by time, so every location appears in all three splits."""
        full = self._make_dataset(series)
        train_f, val_f = self.hparams.train_fraction, self.hparams.val_fraction
        purge = self._purge
        train_idx, val_idx, test_idx = [], [], []

        for pos, n_win in enumerate(full.window_counts):
            block = full.index.series_slice(pos)
            t_end = int(train_f * n_win)
            v_end = int((train_f + val_f) * n_win)
            # Purge the tail of train and val; test runs to the end of the series.
            train_idx.extend(self._limit(block[: max(0, t_end - purge)], "train"))
            val_idx.extend(self._limit(block[t_end : max(t_end, v_end - purge)], "val"))
            test_idx.extend(self._limit(block[v_end:], "test"))

        if purge:
            log.info(f"Purge gap: dropped {purge} window(s) at each split boundary per series")
        self.data_train = Subset(full, train_idx)
        self.data_val = Subset(full, val_idx)
        self.data_test = Subset(full, test_idx)
        self._configure_imputation(full, train_idx)

    def _configure_imputation(self, train_ds, train_idx: list[int]) -> None:
        """Wire the imputation-only knobs that need the train split to be known.

        Resampling is marked on the **train indices only** — the splits here are
        ``Subset`` views over one dataset, so a dataset-wide epoch seed would silently
        unfreeze the val/test masks that every classical bar was measured on. The diurnal table for
        ``fill='interp'`` is likewise fit on train windows alone.

        :param train_ds: The dataset holding the train windows (the full dataset for a
            chronological split, the train dataset for by_location).
        :param train_idx: Train window ids into ``train_ds``.
        """
        if self.hparams.task != "imputation":
            return
        if self.hparams.resample_train_masks:
            train_ds.set_resample_indices(train_idx)
            if self.hparams.persistent_workers and self.hparams.num_workers > 0:
                log.warning(
                    "resample_train_masks=true with persistent_workers=true: workers "
                    "keep a stale epoch and masks will NOT resample. Disable "
                    "persistent_workers."
                )
        if self.hparams.fill == "interp":
            train_ds.fit_diurnal(train_idx)
            for ds in (self.data_val, self.data_test):
                inner = ds.dataset if isinstance(ds, Subset) else ds
                if inner is not train_ds:
                    inner.adopt_diurnal(train_ds._diurnal)

    @staticmethod
    def _location(series) -> str:
        """Location code of a series: the ``<loc>`` of Stage D's ``<loc>_<lamp>_<scenario>``."""
        return str(series.name).split("_")[0]

    def _split_by_location(self, series: list) -> None:
        """Hold out whole series, measuring generalization to unseen locations.

        With ``holdout_locations`` unset the split is positional: the first
        ``train_fraction`` of the series train, the next ``val_fraction`` validate and
        the rest test. With it set, the named locations are the test set
        (leave-one-location-out when it names one), ``val_locations`` validate when
        given, otherwise the series that follows the first holdout in ``csv_paths``
        order (cyclically, skipping holdouts) validates, and everything else trains.
        """
        n = len(series)
        if n < 3:
            log.warning(f"by_location needs >= 3 series, got {n}; falling back to chronological")
            self._split_chronological(series)
            return

        holdouts = self.hparams.holdout_locations
        if holdouts:
            groups = self._named_location_groups(series, list(holdouts))
        else:
            train_f, val_f = self.hparams.train_fraction, self.hparams.val_fraction
            train_end = min(max(1, int(train_f * n)), n - 2)
            val_end = min(max(train_end + 1, int((train_f + val_f) * n)), n - 1)
            groups = (series[:train_end], series[train_end:val_end], series[val_end:])
        log.info(
            "by_location split: "
            + " / ".join(
                f"{k}={[self._location(s) for s in g]}"
                for k, g in zip(("train", "val", "test"), groups, strict=True)
            )
        )
        train_ds, val_ds, test_ds = (self._make_dataset(g) for g in groups)
        limits = {k: self.hparams[f"{k}_limit"] for k in ("train", "val", "test")}

        def cut(ds, split):
            if limits[split] is None:
                return ds, list(range(len(ds)))
            idx = self._limit_splits(ds)[split]
            return Subset(ds, idx), idx

        self.data_train, train_idx = cut(train_ds, "train")
        self.data_val, _ = cut(val_ds, "val")
        self.data_test, _ = cut(test_ds, "test")
        self._configure_imputation(train_ds, train_idx)

    def _named_location_groups(self, series: list, holdouts: list[str]) -> tuple[list, list, list]:
        """Resolve ``holdout_locations`` / ``val_locations`` into (train, val, test) series."""
        codes = [self._location(s) for s in series]
        unknown = [h for h in holdouts if h not in codes]
        if unknown:
            raise ValueError(f"holdout_locations {unknown} not among the loaded series {codes}")
        vals = list(self.hparams.val_locations or [])
        unknown = [v for v in vals if v not in codes]
        if unknown:
            raise ValueError(f"val_locations {unknown} not among the loaded series {codes}")
        overlap = sorted(set(vals) & set(holdouts))
        if overlap:
            raise ValueError(f"val_locations and holdout_locations overlap: {overlap}")
        if not vals:
            # Deterministic rotation: the series after the first holdout, skipping holdouts.
            start = codes.index(holdouts[0])
            for k in range(1, len(codes)):
                cand = codes[(start + k) % len(codes)]
                if cand not in holdouts:
                    vals = [cand]
                    break
        test = [s for s, c in zip(series, codes, strict=True) if c in holdouts]
        val = [s for s, c in zip(series, codes, strict=True) if c in vals]
        train = [
            s for s, c in zip(series, codes, strict=True) if c not in holdouts and c not in vals
        ]
        if not train or not val:
            raise ValueError(
                f"by_location with holdout_locations={holdouts}, val_locations={vals} leaves "
                f"train={len(train)}, val={len(val)} series; at least one of each is required."
            )
        return train, val, test

    # ── dataloaders ───────────────────────────────────────────────────────────
    def _loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        """Build a dataloader with the shared worker settings."""
        workers = self.hparams.num_workers
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers and workers > 0,
            shuffle=shuffle,
        )

    def train_dataloader(self) -> DataLoader:
        """Shuffled training windows."""
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Ordered validation windows."""
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        """Ordered test windows."""
        return self._loader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        """Every window that has a full lookback, targets not required."""
        return self._loader(self.data_predict, shuffle=False)

    def state_dict(self) -> dict[str, Any]:
        """Nothing to checkpoint: the normalizer is stateless and splits are deterministic."""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Counterpart to :meth:`state_dict`; intentionally a no-op."""

    def teardown(self, stage: str | None = None) -> None:
        """No resources to release."""


def series_paths(root: str | Path, scenario: str, locations: list[str], lamp: str) -> list[str]:
    """Build Stage D output paths for a scenario.

    Convenience for configs, mirroring Stage D's
    ``<root>/<scenario>/<loc>_<lamp>_<scenario>.csv`` layout.

    :param root: The ``world-sim`` directory.
    :param scenario: Scenario label, e.g. ``referenceSetting``.
    :param locations: Short location codes.
    :param lamp: ``hps`` or ``led``.
    :return: One path per location.
    """
    base = Path(root) / scenario
    return [str(base / f"{loc}_{lamp}_{scenario}.csv") for loc in locations]
