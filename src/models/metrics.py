"""Per-channel forecasting and imputation metrics.

Plain functional tensor maths over ``(B, M, H)`` predictions and targets, reported per
target rather than pooled: a mean that hides which of temperature, humidity or CO2 is
failing is not much use for a paper.

Every metric takes an optional ``where`` mask with numpy's ``np.mean(where=...)``
meaning — ``True`` includes an entry. Forecasting passes nothing and the computation is
byte-identical to the unmasked version. Imputation passes the **hidden** entries
(``~batch["mask"]``), because reconstructing the entries the model was handed is not the
task; that is the same restriction Time-Series-Library applies as
``metric(preds[masks == 0], trues[masks == 0])``. One definition of RMSE across both
tasks is what keeps their numbers comparable.

These are unit-agnostic. The modules compute them twice: once on normalised values
during the epoch, and once on denormalised values at epoch end so the headline numbers
are in degC, Pa and mg/m3.
"""

from collections.abc import Sequence

import torch

_EPS = 1e-8


def _mean(values: torch.Tensor, where: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over batch and time, restricted to ``where`` when one is given.

    A channel with no included entry yields ``nan`` rather than 0, so that "nothing was
    measured here" cannot be mistaken for "the error was zero". Under whole-channel
    missingness that case happens in normal batches, which is why the aggregate in
    :func:`compute_all_metrics` uses ``nanmean``.

    :param values: ``(B, M, H)`` per-entry quantity.
    :param where: ``(B, M, H)`` bool; ``True`` includes the entry. ``None`` includes all.
    :return: ``(M,)`` mean.
    """
    if where is None:
        return values.mean(dim=(0, 2))
    weight = where.to(values.dtype)
    count = weight.sum(dim=(0, 2))
    total = (values * weight).sum(dim=(0, 2))
    return torch.where(
        count > 0, total / count.clamp(min=1.0), torch.full_like(total, float("nan"))
    )


def rmse_per_target(
    preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
) -> torch.Tensor:
    """Root mean squared error per target.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: ``(M,)`` RMSE.
    """
    return torch.sqrt(_mean((preds - targets) ** 2, where))


def rrmse_per_target(
    preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
) -> torch.Tensor:
    """Relative RMSE per target, in percent of the mean absolute target.

    Three cautions when quoting this number.

    It is only comparable across targets on a **ratio scale**, one with a true zero.
    ``vpAir`` in Pa and ``co2Air`` in ppm qualify. ``tAir`` in degC does not: the same
    forecast expressed in Kelvin would give a completely different percentage, so read
    the temperature figure as an arbitrary-origin ratio, not as a physical error share.

    It is also scale dependent, so it must be computed on denormalised values. Run on
    normalised inputs it divides by a mean that comes from the channel bounds rather
    than from the data.

    For imputation it is close to useless and :func:`nrmse_per_target` should be read
    instead: the denominator is the mean absolute target **over the scored entries**,
    and channels like ``iGlob`` are exactly zero for roughly half the rows, so on a
    hidden-cell subpopulation that denominator collapses.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: ``(M,)`` relative RMSE, in percent.
    """
    scale = _mean(targets.abs(), where) + _EPS
    return 100.0 * rmse_per_target(preds, targets, where) / scale


def nrmse_per_target(
    preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
) -> torch.Tensor:
    """RMSE divided by the targets' own standard deviation over the scored entries.

    Equals ``sqrt(1 - R2)``, so it is scale free and well defined for channels with an
    arbitrary origin or a negative range, which is what :func:`rrmse_per_target` is not.
    It is the right normaliser under this project's fixed-bounds scaling, where a
    channel's normalised error says more about its declared bounds than about the data:
    ``co2Out`` is bounded [0, 1000] but varies over a fraction of that, so its
    normalised RMSE is trivially small.

    Report the standard deviation it divides by alongside it. With one seasonal series
    and a chronological split, the test split's spread is not the training split's.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: ``(M,)`` normalised RMSE.
    """
    return rmse_per_target(preds, targets, where) / (target_sd_per_target(targets, where) + _EPS)


def target_sd_per_target(targets: torch.Tensor, where: torch.Tensor | None = None) -> torch.Tensor:
    """Standard deviation of the targets over the scored entries.

    Exposed because it is the denominator of both :func:`nrmse_per_target` and R2, and a
    reader cannot judge either without seeing it.

    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` includes the entry.
    :return: ``(M,)`` standard deviation.
    """
    centred = targets - _mean(targets, where)[None, :, None]
    return torch.sqrt(_mean(centred**2, where))


def r2_per_target(
    preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
) -> torch.Tensor:
    """Coefficient of determination per target.

    The target mean in the denominator is taken over the **scored** entries too, so R2
    is measured against the variance of exactly the population being predicted.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: ``(M,)`` R-squared.
    """
    ss_res = _mean((targets - preds) ** 2, where)
    ss_tot = _mean((targets - _mean(targets, where)[None, :, None]) ** 2, where)
    return 1.0 - ss_res / (ss_tot + _EPS)


def mean_error_per_target(
    preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
) -> torch.Tensor:
    """Signed mean error per target, i.e. the bias.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: ``(M,)`` mean error, positive when the model under-predicts.
    """
    return _mean(targets - preds, where)


def compute_all_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    target_names: Sequence[str],
    prefix: str = "",
    where: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute every per-target metric plus the mean RMSE.

    :param preds: ``(B, M, H)`` predictions.
    :param targets: ``(B, M, H)`` ground truth.
    :param target_names: One name per target, in channel order.
    :param prefix: Optional key prefix, e.g. ``"val"``.
    :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
    :return: Flat mapping of metric name to value.
    """
    rmse = rmse_per_target(preds, targets, where)
    rrmse = rrmse_per_target(preds, targets, where)
    r2 = r2_per_target(preds, targets, where)

    metrics: dict[str, float] = {}
    for i, name in enumerate(target_names):
        metrics[f"rmse/{name}"] = rmse[i].item()
        metrics[f"rrmse/{name}"] = rrmse[i].item()
        metrics[f"r2/{name}"] = r2[i].item()
    # nanmean, not mean: a channel with no scored entry in this batch is nan, and one
    # such channel would otherwise turn the aggregate — and through it val/rmse_best and
    # the checkpoint callback — into nan. With nothing masked the two agree exactly.
    metrics["rmse/mean"] = rmse.nanmean().item()

    return {f"{prefix}/{k}": v for k, v in metrics.items()} if prefix else metrics


class MaskedChannelStats:
    """Streaming per-channel sufficient statistics for epoch-level metrics.

    Arithmetically identical to concatenating a whole split and calling the functional
    metrics on it, but it keeps six length-``M`` vectors instead of the split. That
    matters for imputation, where the reconstruction covers every channel over the whole
    lookback: at 15 series, stride 1 and ``L = 192`` a validation split is ~226k windows,
    so one buffered ``(n, 22, 192)`` float32 tensor is ~3.8 GB, against ~262 MB for the
    equivalent ``(n, 3, 96)`` forecast.

    Being exact sums rather than an average of per-batch values is also the property the
    buffering existed to guarantee: a mean of per-batch RMSEs is not the epoch's RMSE.

    Unit-agnostic — feed it physical units to get physical metrics.
    """

    def __init__(self, num_channels: int) -> None:
        """Allocate the accumulators.

        :param num_channels: Length of the channel axis, ``M``.
        """
        self.num_channels = num_channels
        self.reset()

    def reset(self) -> None:
        """Zero every accumulator, before a new epoch."""
        z = lambda: torch.zeros(self.num_channels, dtype=torch.float64)  # noqa: E731
        self.n = z()
        self.sq_err = z()
        self.signed_err = z()
        self.sum_t = z()
        self.sum_t2 = z()

    @torch.no_grad()
    def update(
        self, preds: torch.Tensor, targets: torch.Tensor, where: torch.Tensor | None = None
    ) -> None:
        """Accumulate one batch.

        :param preds: ``(B, M, H)`` predictions.
        :param targets: ``(B, M, H)`` ground truth.
        :param where: Optional ``(B, M, H)`` bool; ``True`` scores the entry.
        """
        p = preds.detach().double().cpu()
        t = targets.detach().double().cpu()
        w = torch.ones_like(t) if where is None else where.detach().to(dtype=t.dtype, device="cpu")
        self.n += w.sum(dim=(0, 2))
        self.sq_err += (w * (p - t) ** 2).sum(dim=(0, 2))
        self.signed_err += (w * (t - p)).sum(dim=(0, 2))
        self.sum_t += (w * t).sum(dim=(0, 2))
        self.sum_t2 += (w * t * t).sum(dim=(0, 2))

    def compute(self) -> dict[str, torch.Tensor]:
        """Reduce the accumulators to metrics.

        :return: ``rmse``, ``nrmse``, ``r2``, ``me`` and ``sd`` (the target standard
            deviation each normaliser divides by), each ``(M,)``; ``nan`` for a channel
            that was never scored.
        """
        n = self.n.clamp(min=1.0)
        seen = self.n > 0
        mse = self.sq_err / n
        mean_t = self.sum_t / n
        var_t = (self.sum_t2 / n - mean_t**2).clamp(min=0.0)
        nan = torch.full_like(mse, float("nan"))
        rmse = torch.where(seen, mse.sqrt(), nan)
        sd = torch.where(seen, var_t.sqrt(), nan)
        return {
            "rmse": rmse,
            "nrmse": rmse / (sd + _EPS),
            "r2": torch.where(seen, 1.0 - mse / (var_t + _EPS), nan),
            "me": torch.where(seen, self.signed_err / n, nan),
            "sd": sd,
        }
