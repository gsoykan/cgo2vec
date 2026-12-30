"""LightningModule for greenhouse climate forecasting.

Wraps any backbone with the signature
``forward(x, x_time=None, y_time=None, concept_ids=None) -> (B, M, H)``, so the
ontology-aware and ontology-naive variants differ only in which net is composed —
there is no branch in this file.

Metrics are reported twice. During the epoch they are computed on normalised values,
which is what the loss sees. At epoch end the buffered predictions are denormalised
and the metrics recomputed in physical units, because an RMSE of 0.01 is
uninterpretable while 0.6 degC is the number that belongs in the paper. Buffering also
makes those the true epoch-level metrics rather than a mean of per-batch RMSEs, which
is not the same thing for RMSE or R-squared.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from lightning import LightningModule
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchmetrics import MeanMetric, MinMetric

from src.models.metrics import (
    compute_all_metrics,
    mean_error_per_target,
    r2_per_target,
    rmse_per_target,
    rrmse_per_target,
)
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class ForecastingModule(LightningModule):
    """Train and evaluate a forecasting backbone on windowed greenhouse data."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Any,
        scheduler: Any = None,
        target_names: list[str] | None = None,
        compile: bool = False,  # noqa: A002 - Lightning template convention
    ) -> None:
        """See ``configs/model/*_forecaster.yaml`` for the meaning of each field."""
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
        self.criterion = torch.nn.MSELoss()
        self.target_names = list(target_names or ["tAir", "vpAir", "co2Air"])

        # Rides along with .to(device); replaced in setup() from the datamodule.
        self.register_buffer("concept_ids", torch.zeros((0, 0), dtype=torch.long))
        self._normalizer = None

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_rmse_best = MinMetric()

        # Per-split prediction cache for the epoch-end physical metrics. Not named
        # `_buffers`: that is nn.Module's own registry, and shadowing it silently
        # deregisters every buffer, including concept_ids.
        self._epoch_cache: dict[str, list[dict[str, torch.Tensor]]] = {}
        # Yield only: the target channels' positions inside x, so the persistence baseline
        # (the lookback mean of the target) can be read off the batch. See setup().
        self.task: str | None = None
        self._persistence_idx: list[int] = []

    def setup(self, stage: str) -> None:
        """Adopt the datamodule's metadata and check the model agrees with it.

        Metadata is **validated, not injected**: a silent reshape would hide a
        misconfiguration that only shows up as bad numbers much later.

        :param stage: Lightning stage.
        :raises ValueError: If the model and datamodule disagree.
        """
        dm = getattr(self.trainer, "datamodule", None)
        if dm is not None:
            self._normalizer = getattr(dm, "normalizer", None)
            hp = getattr(dm, "hparams", None)
            self.task = getattr(hp, "task", None) if hp is not None else None
            n_in = getattr(dm, "n_channels", None)
            idx = list(getattr(dm, "target_indices", []) or [])
            # Persistence needs the target in the lookback: true for the yield task when
            # the harvest rate is an input channel (gt_base_crop_harvest), not with the
            # crop-state-only set, where the target sits past the inputs.
            if self.task == "yield" and n_in is not None and idx and max(idx) < n_in:
                self._persistence_idx = idx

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
            if (
                hasattr(dm, "target_indices")
                and hasattr(self.net, "target_indices")
                and list(self.net.target_indices) != list(dm.target_indices)
            ):
                raise ValueError(
                    f"Model target_indices ({list(self.net.target_indices)}) does not "
                    f"match DataModule target_indices ({list(dm.target_indices)}). "
                    f"Set model.net.target_indices={list(dm.target_indices)}."
                )
            if hasattr(dm, "channel_names") and hasattr(dm, "target_indices"):
                self.target_names = [dm.channel_names[i] for i in dm.target_indices]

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

        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the backbone on one batch.

        :param batch: A batch from the datamodule.
        :return: ``(B, M, H)`` forecast.
        """
        return self.net(
            batch["x"],
            x_time=batch.get("x_time"),
            y_time=batch.get("y_time"),
            concept_ids=self.concept_ids if self.concept_ids.numel() else None,
        )

    def model_step(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass plus loss.

        :param batch: A batch from the datamodule.
        :return: ``(loss, preds, targets)``.
        """
        preds = self.forward(batch)
        targets = batch["y"]
        return self.criterion(preds, targets), preds, targets

    def on_train_start(self) -> None:
        """Clear metrics so the sanity-check pass does not pollute epoch 0."""
        self.val_loss.reset()
        self.val_rmse_best.reset()

    def _shared_step(self, batch: dict[str, torch.Tensor], split: str) -> torch.Tensor:
        """Run one step for any split, logging loss and normalised metrics."""
        loss, preds, targets = self.model_step(batch)
        meter = getattr(self, f"{split}_loss")
        meter(loss)
        self.log(f"{split}/loss", meter, on_step=split == "train", on_epoch=True, prog_bar=True)

        for key, value in compute_all_metrics(preds, targets, self.target_names, split).items():
            self.log(key, value, on_step=False, on_epoch=True)

        if split != "train":
            # float() because mixed precision yields bf16/fp16, which numpy cannot take,
            # and because metrics should not inherit the training precision.
            entry = {
                "preds": preds.detach().float().cpu(),
                "targets": targets.detach().float().cpu(),
            }
            if self._persistence_idx:
                # The persistence forecast of a yield window: last week's mean harvest.
                lookback = batch["x"][:, self._persistence_idx, :].detach().float().cpu()
                entry["persistence"] = lookback.mean(dim=-1, keepdim=True)  # (B, M, 1)
                for key in ("series", "start"):
                    if key in batch:
                        entry[key] = batch[key].detach().cpu()
            self._epoch_cache.setdefault(split, []).append(entry)
        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """One training step."""
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """One validation step."""
        self._shared_step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """One test step."""
        self._shared_step(batch, "test")

    def on_train_epoch_end(self) -> None:
        """Log the conditioning gate and, more usefully, the prior's magnitude.

        ``alpha`` starts at zero, so any movement shows the branch is training. It is
        **not** a measure of how much prior is admitted, because the projection it
        scales is trainable as well and the two are not separately identifiable. Read
        ``train/prior_rms`` for that. A prior that stays near zero says the ontology
        was not useful, which is a finding rather than a failure.
        """
        # The input branch logs under the original names, the output branch with "_out".
        for name, suffix in (("conditioner", ""), ("output_conditioner", "_out")):
            conditioner = getattr(self.net, name, None)
            if conditioner is None:
                continue
            self.log(f"train/gate_alpha{suffix}", conditioner.alpha.detach().squeeze())

            # alpha alone is **not** how much prior the model admits. The projection it
            # multiplies is trainable too, so alpha and that projection's scale are not
            # separately identifiable: alpha can grow while the projection shrinks, at
            # constant prior. The prior's own magnitude is the honest diagnostic.
            if self.concept_ids.numel():
                with torch.no_grad():
                    prior = conditioner(self.concept_ids)
                self.log(f"train/prior_rms{suffix}", prior.pow(2).mean().sqrt())
                self.log(f"train/prior_absmax{suffix}", prior.abs().max())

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
        """Denormalise the buffered epoch and log metrics in physical units."""
        buffered = self._epoch_cache.pop(split, [])
        if not buffered or self._normalizer is None:
            return

        preds = torch.cat([b["preds"] for b in buffered], dim=0)
        targets = torch.cat([b["targets"] for b in buffered], dim=0)
        persistence = (
            torch.cat([b["persistence"] for b in buffered], dim=0)
            if all("persistence" in b for b in buffered)
            else None
        )

        # inverse_transform expects the channel axis last, so move (B, M, H) -> (B, H, M).
        to_physical = lambda t: torch.from_numpy(  # noqa: E731 - local alias, reads better inline
            self._normalizer.inverse_transform(
                t.permute(0, 2, 1).numpy(), channels=self.target_names
            )
        ).permute(0, 2, 1)

        preds, targets = to_physical(preds), to_physical(targets)
        rmse = rmse_per_target(preds, targets)
        # RRMSE has to be computed here rather than reused from the normalised pass:
        # it divides by the mean target, and the normalised mean is an artefact of the
        # channel bounds, not a physical quantity.
        rrmse = rrmse_per_target(preds, targets)
        bias = mean_error_per_target(preds, targets)
        # R2 over the whole epoch. The per-batch `{split}/r2/<name>` is an average of
        # per-batch values, which explodes when a batch's targets barely vary (one scalar
        # per window in the yield task); this one is the R2 of the pooled split.
        r2 = r2_per_target(preds, targets)

        for i, name in enumerate(self.target_names):
            self.log(f"{split}/phys/rmse_{name}", rmse[i].item(), prog_bar=split == "val")
            self.log(f"{split}/phys/rrmse_{name}", rrmse[i].item())
            self.log(f"{split}/phys/me_{name}", bias[i].item())
            self.log(f"{split}/phys/r2_{name}", r2[i].item())

        if persistence is not None:
            # The baseline every yield number is read against: last week's mean harvest,
            # and the skill of the model over it (1 = perfect, 0 = no better than persistence).
            persistence = to_physical(persistence)
            rmse_p = rmse_per_target(persistence, targets)
            rrmse_p = rrmse_per_target(persistence, targets)
            for i, name in enumerate(self.target_names):
                self.log(f"{split}/phys/rrmse_persistence_{name}", rrmse_p[i].item())
                self.log(
                    f"{split}/phys/skill_{name}", (1.0 - rmse[i] / (rmse_p[i] + 1e-12)).item()
                )
            if split == "test":
                self._dump_test_windows(buffered, preds, targets, persistence)

    def _dump_test_windows(
        self,
        buffered: list[dict[str, torch.Tensor]],
        preds: torch.Tensor,
        targets: torch.Tensor,
        persistence: torch.Tensor,
    ) -> None:
        """Write one row per test window (``test_windows.csv`` in the run directory).

        Columns: series (position in the datamodule's csv list), start (the window's first
        lookback step), then per target the physical truth, prediction and persistence.
        The offline yield report reads this for the per-site and per-crop-stage tables.
        """
        root = getattr(getattr(self, "trainer", None), "default_root_dir", None)
        if root is None or not all("series" in b and "start" in b for b in buffered):
            return
        series = torch.cat([b["series"] for b in buffered]).numpy()
        start = torch.cat([b["start"] for b in buffered]).numpy()
        columns: dict[str, Any] = {"series": series, "start": start}
        for i, name in enumerate(self.target_names):
            columns[f"truth_{name}"] = targets[:, i, 0].numpy()
            columns[f"pred_{name}"] = preds[:, i, 0].numpy()
            columns[f"persistence_{name}"] = persistence[:, i, 0].numpy()
        pd.DataFrame(columns).to_csv(Path(root) / "test_windows.csv", index=False)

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
