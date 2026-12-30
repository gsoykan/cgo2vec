"""Recurrent forecaster with optional per-variate ontology priors.

Each channel's scalar is embedded, its CGO prior is added, the channels are flattened
into one vector per timestep, a GRU summarises the lookback, and an MLP emits the whole
horizon in one shot (non-autoregressive, so there is no exposure bias and no decoder
input to build).

The value embedding is **shared across channels**, which is what makes the ontology
prior meaningful: without it, a channel is distinguishable only by its position in the
flatten, so the prior is the only source of information about what a channel *is* and
which other channels it relates to.

Tensors stay channel-first ``(B, N, L)`` throughout, matching the data layer. The
sibling projects' backbones expect ``(B, L, N)`` and transpose internally; here the
per-variate axis is the one being conditioned, so keeping it outermost avoids the
round trip.
"""

import torch
from torch import nn

from src.models.components.ontology_conditioner import OntologyConditioner


class GRUForecaster(nn.Module):
    """Per-variate embedding, GRU encoder, MLP horizon decoder."""

    def __init__(
        self,
        num_channels: int,
        target_indices: list[int],
        horizon: int,
        value_dim: int = 8,
        d_model: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
        n_time_features: int = 0,
        decoder_hidden: int = 128,
        conditioner: OntologyConditioner | None = None,
    ) -> None:
        """See ``configs/model/gru_forecaster.yaml`` for the meaning of each field.

        :param conditioner: The ontology branch, or ``None`` for the naive baseline.
            This single argument is the ontology-aware/naive switch.
        """
        super().__init__()
        if conditioner is not None and conditioner.out_dim != value_dim:
            raise ValueError(
                f"conditioner.out_dim ({conditioner.out_dim}) must equal value_dim "
                f"({value_dim}) so the prior can be added to the value embedding."
            )
        self.num_channels = num_channels
        self.target_indices = list(target_indices)
        self.horizon = horizon
        self.value_dim = value_dim
        self.n_time_features = n_time_features
        self.conditioner = conditioner

        self.value_embed = nn.Linear(1, value_dim)
        self.encoder = nn.GRU(
            input_size=num_channels * value_dim + n_time_features,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, decoder_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden, len(self.target_indices) * horizon),
        )

    @property
    def is_ontology_aware(self) -> bool:
        """Whether the ontology conditioning branch is present."""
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
        :param x_time: ``(B, L, F)`` time features, if enabled.
        :param y_time: ``(B, H, F)`` future time features; unused by this
            non-autoregressive decoder, accepted for interface parity.
        :param concept_ids: ``(N, R)`` ids, required when a conditioner is present.
        :return: ``(B, M, H)`` forecast.
        :raises ValueError: If the input or the conditioning inputs do not match.
        """
        b, n, _ = x.shape
        if n != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {n}")

        tokens = self.value_embed(x.unsqueeze(-1))  # (B, N, L, d_v)

        if self.conditioner is not None:
            if concept_ids is None:
                raise ValueError(
                    "This model is ontology-aware but received no concept_ids. "
                    "Set data.mapping_path and data.registry_path, or use a config "
                    "with net.conditioner=null for the naive baseline."
                )
            # (N, d_v) broadcast over batch and time: every step of a channel gets
            # the same prior, because a channel's identity does not change with time.
            tokens = tokens + self.conditioner(concept_ids)[None, :, None, :]

        seq = tokens.permute(0, 2, 1, 3).reshape(b, -1, n * self.value_dim)  # (B, L, N*d_v)
        if self.n_time_features > 0:
            if x_time is None:
                raise ValueError(f"n_time_features={self.n_time_features} but x_time is None")
            seq = torch.cat([seq, x_time], dim=-1)

        _, hidden = self.encoder(seq)
        out = self.decoder(hidden[-1])  # (B, M*H)
        return out.view(b, len(self.target_indices), self.horizon)
