"""Flatten-and-project forecasting baseline, optionally conditioned on CGO priors.

One linear map from the whole lookback window to the whole horizon. Linear baselines
are notoriously hard to beat on multivariate forecasting, so this is the floor that
tells you whether a heavier model is earning its keep.

**The prior enters multiplicatively here.** An additive prior would be strictly worse,
not merely different: this model is affine in ``x`` and the prior does not depend on
``x``, so adding it anywhere shifts the output by one constant vector that
``project.bias`` already represents. The prior would then have no per-channel effect at
all. Applying it as a per-channel gain instead,

    x'[b, n, l] = x[b, n, l] * (1 + alpha * g(prior_n))

keeps the model a linear map of the input while letting the ontology decide how much
each channel contributes. At ``alpha = 0`` the gain is exactly 1, so this variant still
starts numerically identical to the naive baseline, which is the property that makes
the comparison controlled.

The gain is still **absorbable** here, into ``project.weight`` rather than the bias,
because this model has free per-channel weights. So a difference against the naive run
remains an optimisation effect. ``DLinearForecaster`` via the TimeSeriesLibrary adapter
shares its weights across channels and is the first backbone where that is not true.
"""

import torch
from torch import nn


class LinearForecaster(nn.Module):
    """Linear map from the flattened lookback to the flattened horizon."""

    def __init__(
        self,
        num_channels: int,
        target_indices: list[int],
        lookback: int,
        horizon: int,
        n_time_features: int = 0,
        conditioner: nn.Module | None = None,
    ) -> None:
        """See ``configs/model/linear_forecaster.yaml`` for the meaning of each field.

        :param n_time_features: Accepted for interface parity; time features are
            ignored, since the lookback already carries the diurnal signal.
        :param conditioner: ``None`` for the ontology-naive baseline. An
            :class:`~src.models.components.ontology_conditioner.OntologyConditioner`
            whose ``out_dim`` is 1 (one gain per channel) or ``lookback`` (one gain
            per channel and lag) for the ontology-aware variant.
        :raises ValueError: If the conditioner's width fits neither gain layout.
        """
        super().__init__()
        self.num_channels = num_channels
        self.target_indices = list(target_indices)
        self.lookback = lookback
        self.horizon = horizon
        self.n_time_features = n_time_features
        self.project = nn.Linear(num_channels * lookback, len(self.target_indices) * horizon)

        if conditioner is not None and conditioner.out_dim not in (1, lookback):
            raise ValueError(
                f"conditioner.out_dim must be 1 (one gain per channel) or {lookback} "
                f"(one gain per channel and lag), got {conditioner.out_dim}."
            )
        self.conditioner = conditioner

    @property
    def is_ontology_aware(self) -> bool:
        """Whether a conditioning branch is attached."""
        return self.conditioner is not None

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor | None = None,
        y_time: torch.Tensor | None = None,
        concept_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forecast the target channels over the horizon.

        :param x: ``(B, N, L)`` normalised lookback window.
        :param x_time: Ignored.
        :param y_time: Ignored.
        :param concept_ids: ``(N, R)`` concept ids; required when a conditioner is set.
        :return: ``(B, M, H)`` forecast.
        :raises ValueError: If the input shape does not match the configuration, or a
            conditioner is set but no concept ids were supplied.
        """
        b, n, seq_len = x.shape
        if (n, seq_len) != (self.num_channels, self.lookback):
            raise ValueError(
                f"Expected (N={self.num_channels}, L={self.lookback}), got ({n}, {seq_len})"
            )

        if self.conditioner is not None:
            if concept_ids is None:
                raise ValueError(
                    "A conditioner is attached but no concept_ids were passed, so the "
                    "prior would be undefined. Pass concept_ids, or set conditioner=null."
                )
            # exp(), not 1 + prior: a gain must stay positive. With an additive
            # parameterisation the gate can drive alpha * prior below -1, which flips the
            # sign of the input and diverges (DLinear did exactly this: alpha reached
            # -0.83 and val RMSE went to 13 degC). In log space the gain is positive by
            # construction, and prior=0 still gives exactly 1, so unmapped channels are
            # untouched and the zero-gate start is preserved.
            # (N, out_dim) -> (1, N, out_dim), broadcasting over batch and, when
            # out_dim == 1, over the lookback.
            x = x * torch.exp(self.conditioner(concept_ids).unsqueeze(0))

        out = self.project(x.reshape(b, -1))
        return out.view(b, len(self.target_indices), self.horizon)
