"""Temporal convolutional forecaster with optional per-variate ontology priors.

The convolutional counterpart of :class:`~src.models.components.gru_forecaster.GRUForecaster`:
same per-variate value embedding, same conditioning site, same one-shot MLP decoder; only
the sequence encoder differs. It is the TCN of Bai et al. (2018), "An Empirical Evaluation
of Generic Convolutional and Recurrent Networks for Sequence Modeling": dilated causal
convolutions with dilation ``2**i``, two convolutions per block, residual connections, and
weight normalisation. The receptive field is ``1 + 2 * (kernel_size - 1) * (2**num_layers - 1)``
steps, so four layers with kernel 3 see 61 steps, enough for the 48-step lookback.

The prior is constant over batch and time and the first convolution is affine, so this
pair reads like the GRU's: a difference against the naive model is an optimisation
effect rather than added capability. (The fold into the first convolution's bias is not
exact here, because causal zero padding means the first few steps of the window see fewer
taps of the constant, but nothing relational survives either way: the prior can only act
as a fixed per-channel offset.)

Tensors stay channel-first ``(B, N, L)`` throughout, matching the data layer.
"""

import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from src.models.components.ontology_conditioner import OntologyConditioner


class CausalConv1d(nn.Module):
    """1-D convolution that only sees the past: left padding, then trim the right."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        use_weight_norm: bool = True,
    ) -> None:
        """Build the convolution.

        :param in_channels: Input width.
        :param out_channels: Output width.
        :param kernel_size: Taps per convolution.
        :param dilation: Spacing between taps.
        :param use_weight_norm: Weight normalisation, as in the reference TCN.
        """
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=self.padding, dilation=dilation
        )
        self.conv = weight_norm(conv) if use_weight_norm else conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, L) -> (B, C_out, L)``, output at ``t`` depends on inputs ``<= t``."""
        out = self.conv(x)
        return out[:, :, : -self.padding] if self.padding > 0 else out


class TemporalBlock(nn.Module):
    """Two dilated causal convolutions with ReLU, dropout and a residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
        use_weight_norm: bool = True,
    ) -> None:
        """Build one block; the residual uses a 1x1 convolution when widths differ."""
        super().__init__()
        self.conv1 = CausalConv1d(
            in_channels, out_channels, kernel_size, dilation, use_weight_norm
        )
        self.conv2 = CausalConv1d(
            out_channels, out_channels, kernel_size, dilation, use_weight_norm
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, L) -> (B, C_out, L)``."""
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TemporalConvNet(nn.Module):
    """A stack of temporal blocks with dilation doubling at every layer."""

    def __init__(
        self,
        num_inputs: int,
        num_channels: list[int],
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_weight_norm: bool = True,
    ) -> None:
        """Build the stack.

        :param num_inputs: Input width.
        :param num_channels: Output width per layer; its length is the depth.
        :param kernel_size: Taps per convolution.
        :param dropout: Dropout inside each block.
        :param use_weight_norm: Weight normalisation on every convolution.
        """
        super().__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            layers.append(
                TemporalBlock(
                    in_channels, out_channels, kernel_size, 2**i, dropout, use_weight_norm
                )
            )
        self.network = nn.Sequential(*layers)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2 ** len(num_channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, L) -> (B, C_out, L)``."""
        return self.network(x)


class TCNForecaster(nn.Module):
    """Per-variate embedding, dilated causal convolutions, MLP horizon decoder."""

    def __init__(
        self,
        num_channels: int,
        target_indices: list[int],
        horizon: int,
        value_dim: int = 8,
        d_model: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_weight_norm: bool = True,
        n_time_features: int = 0,
        decoder_hidden: int = 128,
        conditioner: OntologyConditioner | None = None,
    ) -> None:
        """See ``configs/model/tcn_forecaster.yaml`` for the meaning of each field.

        :param conditioner: The ontology branch, or ``None`` for the naive baseline.
            This single argument is the ontology-aware/naive switch.
        :raises ValueError: If the conditioner's width does not match ``value_dim``.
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
        self.encoder = TemporalConvNet(
            num_inputs=num_channels * value_dim + n_time_features,
            num_channels=[d_model] * num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
            use_weight_norm=use_weight_norm,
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

    @property
    def receptive_field(self) -> int:
        """How many past steps the last output can see."""
        return self.encoder.receptive_field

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
        :param y_time: Unused by this one-shot decoder; accepted for interface parity.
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
            # (N, d_v) broadcast over batch and time: a channel's identity is constant.
            tokens = tokens + self.conditioner(concept_ids)[None, :, None, :]

        seq = tokens.permute(0, 2, 1, 3).reshape(b, -1, n * self.value_dim)  # (B, L, N*d_v)
        if self.n_time_features > 0:
            if x_time is None:
                raise ValueError(f"n_time_features={self.n_time_features} but x_time is None")
            seq = torch.cat([seq, x_time], dim=-1)

        hidden = self.encoder(seq.transpose(1, 2))  # (B, d_model, L), causal
        out = self.decoder(hidden[:, :, -1])  # last step sees the whole receptive field
        return out.view(b, len(self.target_indices), self.horizon)
