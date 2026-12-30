"""LightningModule for greenhouse sensor imputation.

Wraps any backbone with the signature
``forward(x, mask, x_time=None, concept_ids=None) -> (B, N, L)``, so the ontology-aware
and ontology-naive variants differ only in which net is composed — there is no branch in
this file. The sibling of :class:`~src.models.forecasting_module.ForecastingModule`, and
deliberately its mirror: same hyperparameter handling, same validate-don't-inject
``setup``, same gate diagnostics, same optimiser plumbing.

Three things are specific to the task.

**The loss scores only the entries the dataset hid.** Reconstructing the entries the
model was handed is not imputation, and at a 20 % missing rate including them would
dilute the signal about fivefold and reward a model that learns to copy its input.
Time-Series-Library's ``exp_imputation`` restricts the same way. On top of that the
loss is restricted to the **scored** channels and normalised **per channel**: pooled
over all channels with one global denominator, a channel's gradient weight is set by
its span in the hardcoded ``DOMAIN_BOUNDS`` min-max table — an arbitrary number — and
the channels the headline never averages over dilute the ones it does. Every channel
is still reconstructed and reported; only the objective is confined to what is scored.

**Every channel is reported, not a target subset.** Imputation reconstructs the whole
input, so the channel axis is all ``N`` inputs rather than the ``M`` forecast targets.

**Epoch-level physical metrics are streamed, not buffered.** ``ForecastingModule``
caches a split's predictions and denormalises at epoch end; the same cache here is
~3.8 GB per tensor at the full setting (see
:class:`~src.models.metrics.MaskedChannelStats` for the arithmetic). Sufficient
statistics give the identical numbers — exact epoch-level sums, not an average of
per-batch values — in six length-``N`` vectors.
"""

from typing import Any

import torch
from lightning import LightningModule
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchmetrics import MeanMetric, MinMetric

from src.models.metrics import MaskedChannelStats, compute_all_metrics
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Channels put in the progress bar when the datamodule does not say otherwise. The three
# indoor climate variables, which is what a grower and the paper both look at first.
HEADLINE_CHANNELS = ("tAir", "vpAir", "co2Air")


class ImputationModule(LightningModule):
    """Train and evaluate an imputation backbone on windowed greenhouse data."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Any,
        scheduler: Any = None,
        channel_names: list[str] | None = None,
        scored_channels: list[str] | None = None,
        compile: bool = False,  # noqa: A002 - Lightning template convention
    ) -> None:
        """See ``configs/model/*_imputer.yaml`` for the meaning of each field.

        :param scored_channels: Channels the headline metrics average over. ``None``
            scores every channel. Channels outside it are still reconstructed, still
            trained on and still reported individually — they are only left out of the
            aggregate, because a channel that is constant or an exact function of its
            siblings contributes a free win that no model comparison can resolve.
        """
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])
        # OmegaConf containers do not survive torch.load(weights_only=True) on
        # PyTorch >= 2.6, so keep hparams plain Python.
        for key in list(self.hparams.keys()):
            value = self.hparams[key]
            if isinstance(value, DictConfig | ListConfig):
                self.hparams[key] = OmegaConf.to_container(value, resolve=True)

        self.net = net
        # Underscore-prefixed so Lightning does not mistake the partials for modules.
        self._optimizer = optimizer
        self._scheduler = scheduler
        self.channel_names = list(channel_names or [])
        self.scored_channels = list(scored_channels) if scored_channels else None

        # Rides along with .to(device); replaced in setup() from the datamodule.
        self.register_buffer("concept_ids", torch.zeros((0, 0), dtype=torch.long))
        # Denormalisation is per-channel affine, so two vectors are the whole of it and
        # the epoch statistics can be accumulated in physical units on-device.
        self.register_buffer("norm_lo", torch.zeros(0))
        self.register_buffer("norm_span", torch.ones(0))
        # 1.0 on the scored channels, 0.0 elsewhere; filled in setup() once the channel
        # names are known. Rides along with .to(device) like the buffers above.
        self.register_buffer("loss_mask", torch.zeros(0))

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_rmse_best = MinMetric()

        self._stats: dict[str, MaskedChannelStats] = {}

    # ── setup ────────────────────────────────────────────────────────────────
    def setup(self, stage: str) -> None:
        """Adopt the datamodule's metadata and check the model agrees with it.

        Metadata is **validated, not injected**: a silent reshape would hide a
        misconfiguration that only shows up as bad numbers much later. Unlike the
        forecasting module there is no ``target_indices`` check — this task has no
        target subset, and the module owns which invariants its task has.

        :param stage: Lightning stage.
        :raises ValueError: If the model and datamodule disagree.
        """
        dm = getattr(self.trainer, "datamodule", None)
        if dm is not None:
            if (
                hasattr(dm, "n_channels")
                and hasattr(self.net, "num_channels")
                and self.net.num_channels != dm.n_channels
            ):
                raise ValueError(
                    f"Model num_channels ({self.net.num_channels}) does not match "
                    f"DataModule n_channels ({dm.n_channels}). "
                    f"Set model.net.num_channels={dm.n_channels}."
                )
            if hasattr(dm, "channel_names"):
                # Inputs only: a target-only channel is never part of `x`, so it cannot
                # be reconstructed and must not claim a row in the metric tables.
                n_in = getattr(dm, "n_channels", len(dm.channel_names))
                self.channel_names = list(dm.channel_names[:n_in])
            # The datamodule is the authority: it also owns `always_observed`, and the
            # two have to agree or the headline would average over channels that were
            # never hidden and therefore never scored.
            if getattr(dm, "scored_channels", None) is not None:
                self.scored_channels = list(dm.scored_channels)

            normalizer = getattr(dm, "normalizer", None)
            if normalizer is not None and self.channel_names:
                idx = [normalizer.channels.index(c) for c in self.channel_names]
                self.norm_lo = torch.as_tensor(normalizer.lo[idx], dtype=torch.float32)
                self.norm_span = torch.as_tensor(normalizer.span[idx], dtype=torch.float32)

            # The dataset's fill mode and the backbone's hidden_fill must be chosen as a
            # pair, because the fork's imputation paths re-zero masked positions
            # (masked_fill(mask == 0, 0)): a filled input only survives when the adapter
            # hands the fork an all-observed mask ('keep'/'learned'), and 'keep' with a
            # zero-filled input would train on zeros the model cannot even recognise as
            # missing. Misconfiguring this silently trains the wrong arm, so it raises.
            dm_fill = getattr(dm.hparams, "fill", "zero")
            net_fill = getattr(self.net, "hidden_fill", "zero")
            if dm_fill == "interp" and net_fill != "keep":
                raise ValueError(
                    "data.fill=interp requires model.net.hidden_fill=keep: with "
                    f"hidden_fill={net_fill!r} the fork re-zeroes the interp-filled "
                    "entries and the arm silently degenerates to zero-fill."
                )
            if net_fill == "keep" and dm_fill != "interp":
                raise ValueError(
                    "model.net.hidden_fill=keep requires data.fill=interp: with "
                    f"data.fill={dm_fill!r} the model would see zeros it cannot "
                    "distinguish from real values, with no mask to tell it."
                )
            if net_fill == "learned" and dm_fill != "zero":
                raise ValueError(
                    "model.net.hidden_fill=learned requires data.fill=zero: the learned "
                    "missing value replaces the dataset's zeros, so any other fill "
                    "would be overwritten and wasted."
                )

            if getattr(dm.hparams, "missing_rate", None) == 0:
                log.warning(
                    "data.missing_rate is 0, so nothing is hidden: the masked loss has no "
                    "entries to score and every metric will be nan. Set it above 0."
                )

            if getattr(self.net, "is_ontology_aware", False):
                if not getattr(dm, "has_concept_ids", False):
                    raise ValueError(
                        "The model is ontology-aware but the DataModule resolved no "
                        "concept ids, so the prior would be identically zero. Set "
                        "data.mapping_path and data.registry_path, or use "
                        "model.net.conditioner=null for the naive baseline."
                    )
                self.concept_ids = dm.concept_ids.to(self.device)
                log.info(
                    f"Ontology conditioning active: concept_ids {tuple(self.concept_ids.shape)}"
                )

        if not self.channel_names:
            self.channel_names = [f"ch{i}" for i in range(getattr(self.net, "num_channels", 0))]
        self._scored_index = self._resolve_scored()
        mask = torch.zeros(len(self.channel_names))
        mask[self._scored_index] = 1.0
        self.loss_mask = mask.to(self.loss_mask.device)

        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def _resolve_scored(self) -> list[int]:
        """Positions of the headline channels within ``channel_names``.

        :raises ValueError: If a requested channel is not among the inputs.
        """
        if self.scored_channels is None:
            return list(range(len(self.channel_names)))
        missing = [c for c in self.scored_channels if c not in self.channel_names]
        if missing:
            raise ValueError(
                f"scored_channels {missing} are not input channels. Available: "
                f"{self.channel_names}."
            )
        return [self.channel_names.index(c) for c in self.scored_channels]

    # ── steps ────────────────────────────────────────────────────────────────
    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the backbone on one batch.

        :param batch: A batch from the datamodule.
        :return: ``(B, N, L)`` reconstruction.
        """
        return self.net(
            batch["x"],
            batch["mask"],
            x_time=batch.get("x_time"),
            concept_ids=self.concept_ids if self.concept_ids.numel() else None,
        )

    def model_step(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass plus the masked loss.

        The loss is the mean over **scored channels** of each channel's mean squared
        error over its own hidden entries. Two deliberate choices, both about who sets
        the gradient weights: restricting to the scored set stops channels the headline
        never averages over from diluting the ones it does, and the per-channel
        denominator stops a channel's weight being its hidden-entry share of the batch —
        under ``loco`` whole windows hide one channel each, so a global denominator
        would weight channels by how many windows in the batch happened to hide them.

        Written as weighted reductions rather than boolean indexing: indexing by a mask
        needs the number of selected elements on the host, which forces a device sync
        every step.

        :param batch: A batch from the datamodule.
        :return: ``(loss, preds, targets, hidden)``. ``hidden`` covers every channel;
            only the loss is confined to the scored set, metrics still report all.
        """
        preds = self.forward(batch)
        targets = batch["y"]
        hidden = ~batch["mask"]
        weight = hidden.to(preds.dtype)
        if self.loss_mask.numel() == weight.shape[1]:
            weight = weight * self.loss_mask[None, :, None]
        sq = (preds - targets) ** 2 * weight
        counts = weight.sum(dim=(0, 2))  # (N,) hidden entries per channel
        per_channel = sq.sum(dim=(0, 2)) / counts.clamp(min=1.0)
        n_active = (counts > 0).to(per_channel.dtype).sum().clamp(min=1.0)
        loss = per_channel.sum() / n_active
        return loss, preds, targets, hidden

    def on_train_start(self) -> None:
        """Clear metrics so the sanity-check pass does not pollute epoch 0."""
        self.val_loss.reset()
        self.val_rmse_best.reset()

    def on_train_epoch_start(self) -> None:
        """Advance the training masks when the datamodule enabled per-epoch resampling.

        A no-op otherwise: ``set_epoch`` only moves the seed of windows the datamodule
        marked as train, so eval masks stay frozen whatever happens here.
        """
        dm = getattr(self.trainer, "datamodule", None)
        ds = getattr(dm, "data_train", None)
        ds = getattr(ds, "dataset", ds)  # unwrap a chronological split's Subset
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(self.current_epoch)

    def _shared_step(self, batch: dict[str, torch.Tensor], split: str) -> torch.Tensor:
        """Run one step for any split, logging loss and normalised metrics."""
        loss, preds, targets, hidden = self.model_step(batch)
        meter = getattr(self, f"{split}_loss")
        meter(loss)
        self.log(f"{split}/loss", meter, on_step=split == "train", on_epoch=True, prog_bar=True)

        metrics = compute_all_metrics(preds, targets, self.channel_names, split, where=hidden)
        # Replace the all-channel aggregate with one over the scored subset: a constant
        # or algebraically recoverable channel is a free win that dilutes the headline.
        metrics[f"{split}/rmse/mean"] = float(
            torch.nanmean(
                torch.tensor(
                    [metrics[f"{split}/rmse/{self.channel_names[i]}"] for i in self._scored_index]
                )
            )
        )
        for key, value in metrics.items():
            self.log(key, value, on_step=False, on_epoch=True)

        # A model whose observed-entry error is near zero while its hidden-entry error is
        # high has learned to copy its input rather than to impute.
        obs = compute_all_metrics(preds, targets, self.channel_names, where=batch["mask"])
        self.log(f"{split}/rmse_obs/mean", obs["rmse/mean"], on_step=False, on_epoch=True)

        if split != "train":
            self._stats.setdefault(split, MaskedChannelStats(len(self.channel_names))).update(
                self._to_physical(preds), self._to_physical(targets), hidden
            )
        return loss

    def _to_physical(self, values: torch.Tensor) -> torch.Tensor:
        """Denormalise ``(B, N, L)`` in place of the forecasting module's numpy round trip."""
        if self.norm_span.numel() != values.shape[1]:
            return values
        return values * self.norm_span[None, :, None] + self.norm_lo[None, :, None]

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """One training step."""
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """One validation step."""
        self._shared_step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """One test step."""
        self._shared_step(batch, "test")

    # ── epoch ends ───────────────────────────────────────────────────────────
    def on_train_epoch_end(self) -> None:
        """Log the conditioning gate and, more usefully, the prior's magnitude.

        ``alpha`` starts at zero, so any movement shows the branch is training. It is
        **not** a measure of how much prior is admitted, because the projection it
        scales is trainable as well and the two are not separately identifiable. Read
        ``train/prior_rms`` for that. A prior that stays near zero says the ontology
        was not useful, which is a finding rather than a failure.
        """
        conditioner = getattr(self.net, "conditioner", None)
        if conditioner is None:
            return
        self.log("train/gate_alpha", conditioner.alpha.detach().squeeze())
        if self.concept_ids.numel():
            with torch.no_grad():
                prior = conditioner(self.concept_ids)
            self.log("train/prior_rms", prior.pow(2).mean().sqrt())
            self.log("train/prior_absmax", prior.abs().max())

    def on_validation_epoch_end(self) -> None:
        """Track the best RMSE and report physical-unit metrics."""
        rmse_mean = self.trainer.callback_metrics.get("val/rmse/mean")
        if rmse_mean is not None:
            self.val_rmse_best(rmse_mean)
            self.log("val/rmse_best", self.val_rmse_best.compute(), prog_bar=True)
        self._log_physical_metrics("val")

    def on_test_epoch_end(self) -> None:
        """Report physical-unit metrics for the test split."""
        self._log_physical_metrics("test")

    @torch.no_grad()
    def _log_physical_metrics(self, split: str) -> None:
        """Log the epoch's metrics in physical units, per channel.

        ``sd`` is logged beside ``nrmse`` and ``r2`` on purpose: both divide by it, and
        with one seasonal series on a chronological split the test split's spread is not
        the training split's, so neither number can be read without it.
        """
        stats = self._stats.pop(split, None)
        if stats is None:
            return
        out = stats.compute()
        for i, name in enumerate(self.channel_names):
            self.log(
                f"{split}/phys/rmse_{name}",
                out["rmse"][i].item(),
                prog_bar=split == "val" and name in HEADLINE_CHANNELS,
            )
            self.log(f"{split}/phys/nrmse_{name}", out["nrmse"][i].item())
            self.log(f"{split}/phys/r2_{name}", out["r2"][i].item())
            self.log(f"{split}/phys/me_{name}", out["me"][i].item())
            self.log(f"{split}/phys/sd_{name}", out["sd"][i].item())
        if self._scored_index:
            idx = torch.tensor(self._scored_index)
            self.log(f"{split}/phys/nrmse_scored_mean", out["nrmse"][idx].nanmean().item())
            self.log(f"{split}/phys/r2_scored_mean", out["r2"][idx].nanmean().item())

    def configure_optimizers(self) -> dict[str, Any]:
        """Build the optimizer and optional scheduler from their Hydra partials."""
        optimizer = self._optimizer(params=self.trainer.model.parameters())
        if self._scheduler is None:
            return {"optimizer": optimizer}
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self._scheduler(optimizer=optimizer),
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
