"""Cross-channel lagged linear imputer - the diagnostic probe, not an arm.

The classical bar that matters for the loco and channel regimes is the lagged
cross-channel ridge in ``scripts/imputation_baselines.py``: the other channels at the
offsets ``_LAGS`` plus sin/cos time-of-day, with optimal linear weights. This module is
that design re-expressed as a torch model, trained with the pipeline's own dataloader,
fill, masks and loss.

Its purpose is attribution, and only that. If it lands near the ridge bar, the pipeline
representation is sound and a deficit of a deep arm is the deep model's own
(capacity, budget, inductive bias). If it lands near the deep arm instead, the pipeline
is leaking performance before any model sees the data - the fill semantics, the loss,
or the masks. Do not report it as an arm: it exists to be compared against the ridge,
not against the models.

One deliberate difference from the ridge: the ridge is fit on the complete training
truth, while this trains on the same masked inputs the deep arms get. That is the point
- the gap between this probe and the ridge *is* the cost of the pipeline's
representation, which is exactly the quantity under diagnosis.

The target channel's own values are excluded from its regressors by a fixed weight
mask, as the ridge excludes them, so observed entries of the target cannot be copied
through and the probe measures cross-channel reconstruction and nothing else.
"""

import torch
from torch import nn

# The ridge's offsets, in steps. Kept identical to scripts/imputation_baselines.py so
# "this probe" and "that bar" name the same design.
LAGS = (-24, -12, -6, -3, 0, 3, 6, 12, 24)


class LinearImputer(nn.Module):
    """Per-channel linear map over the *other* channels at several lags plus time."""

    def __init__(
        self,
        num_channels: int,
        lookback: int,
        horizon: int = 1,
        n_time_features: int = 0,
        lags: tuple[int, ...] = LAGS,
        hidden_fill: str = "zero",
        conditioner: nn.Module | None = None,
    ) -> None:
        """See ``configs/model/linear_imputer.yaml`` for the meaning of each field.

        :param horizon: Accepted and ignored, for experiment-config parity.
        :param n_time_features: When >= 2 the first two features (sin/cos time-of-day,
            the layout ``time_features`` emits) join the regressors, matching the
            ridge's calendar columns.
        :param lags: Offsets in steps, clamped at the window edges like the ridge's.
        :param hidden_fill: Declares the input diet for ``ImputationModule.setup``'s
            fill validation. ``zero`` for zero-filled inputs, ``keep`` when the dataset
            interp-fills (``data.fill=interp``). The probe itself uses ``x`` as given
            either way; unlike ``TSLibImputer`` there is no fork to re-zero anything.
        :param conditioner: Must stay ``None``; the probe is deliberately naive.
        :raises ValueError: If a conditioner is passed or ``hidden_fill`` is unknown.
        """
        super().__init__()
        if conditioner is not None:
            raise ValueError(
                "LinearImputer is a diagnostic probe and takes no conditioner: an "
                "ontology-aware probe would no longer be the ridge's design."
            )
        if hidden_fill not in ("zero", "keep"):
            raise ValueError(f"hidden_fill must be 'zero' or 'keep', got {hidden_fill!r}")
        self.num_channels = num_channels
        self.lookback = lookback
        self.horizon = horizon
        self.n_time_features = n_time_features
        self.lags = tuple(lags)
        self.hidden_fill = hidden_fill

        n_feat = num_channels * len(self.lags) + (2 if n_time_features >= 2 else 0)
        self.weight = nn.Parameter(torch.zeros(num_channels, n_feat))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        nn.init.normal_(self.weight, std=0.01)

        # False where a feature is the output channel itself (at any lag): the ridge
        # regresses on the *other* channels, and without this the probe could copy the
        # target's observed entries straight through.
        allowed = torch.ones(num_channels, n_feat, dtype=torch.bool)
        for c in range(num_channels):
            for k in range(len(self.lags)):
                allowed[c, k * num_channels + c] = False
        self.register_buffer("feature_mask", allowed)

    @property
    def is_ontology_aware(self) -> bool:
        """Always ``False``: the probe is deliberately naive."""
        return False

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        x_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct the whole lookback window.

        :param x: ``(B, N, L)`` normalised window, hidden entries filled per the dataset.
        :param mask: Accepted for interface parity; the regressors are the filled ``x``,
            exactly as the ridge sees interp/diurnal-filled regressors rather than a mask.
        :param x_time: ``(B, L, F)`` time features; first two are sin/cos time-of-day.
        :param concept_ids: Ignored (the probe is naive).
        :return: ``(B, N, L)`` reconstruction.
        :raises ValueError: If the input shape does not match the configuration.
        """
        b, n, seq_len = x.shape
        if (n, seq_len) != (self.num_channels, self.lookback):
            raise ValueError(
                f"Expected (N={self.num_channels}, L={self.lookback}), got ({n}, {seq_len})"
            )

        t = torch.arange(seq_len, device=x.device)
        # (B, K*N, L): each lag block is the whole window shifted and edge-clamped,
        # mirroring lagged_design in scripts/imputation_baselines.py.
        feats = torch.cat(
            [x[:, :, (t + lag).clamp(0, seq_len - 1)] for lag in self.lags], dim=1
        )
        if self.n_time_features >= 2 and x_time is not None:
            feats = torch.cat([feats, x_time[:, :, :2].transpose(1, 2).to(x.dtype)], dim=1)

        w = self.weight * self.feature_mask
        return torch.einsum("bfl,nf->bnl", feats, w) + self.bias[None, :, None]
