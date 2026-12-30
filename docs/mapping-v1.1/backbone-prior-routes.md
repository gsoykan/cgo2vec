# Where a channel's prior can reach the target, per backbone

Two questions per backbone, asked for a non-target input channel (example: `iGlob`) and a
forecast target (example: `tAir`):

1. Does `iGlob`'s **data** reach the `tAir` forecast?
2. Can `iGlob`'s **prior** add information the naive model cannot represent?

The answers come from reading the code. Paths are relative to the repository root.

| Model | `iGlob` data reaches `tAir`? | `iGlob` prior adds new information? | Where the prior folds |
|---|---|---|---|
| DLinear | no | no | — (each channel is computed alone) |
| PatchTST | no (only through BatchNorm statistics) | no | — (channels are processed independently) |
| iTransformer | yes | **yes** | nowhere |
| TimeXer | yes | **yes** | nowhere |
| GRU | yes | in practice no | the GRU input bias |
| TCN | yes | in practice no | the first convolution's bias (except the padded start of the window) |
| Linear | yes | in practice no | `project.weight` |
| Crossformer | yes | in practice no | `enc_pos_embedding` |
| Transformer | yes | in practice no | the `Conv1d` value-embedding weights |

"Folds" means the naive model already has a free parameter that can produce the same
effect as the prior. A difference between naive and conditioned runs is then an
optimisation effect, not new information.

## Per backbone

**DLinear** (`TimeSeriesLibrary/models/DLinear.py:55–82`). Each channel's history is
decomposed and mapped to its own forecast by a `Linear` along the time axis. With
`individual: false` all channels share that `Linear`. The prior is added to the channel's
own forecast row. Nothing mixes channels. The output is cut to the targets
(`src/models/components/tslib_backbone.py:347`), so the loss never sees `iGlob`'s row.

**PatchTST** (`TimeSeriesLibrary/models/PatchTST.py:89–125`). The channel axis is folded
into the batch. Each channel is normalised, patched and encoded on its own. Attention runs
over the patches of one channel. The only cross-channel path is the encoder's
`BatchNorm1d` (`PatchTST.py:64`), whose statistics cover all tokens in the batch. That
path shares a scale statistic, not a relation.

**iTransformer**. Each channel's whole series becomes one variate token through a `Linear`
shared by all channels. The prior is added to the token before cross-variate attention.
There is no free per-channel parameter, so the prior is the only source of channel
identity and of relational content.

**TimeXer** (`TimeSeriesLibrary/models/TimeXer.py`, `features: M`). Each channel is embedded
twice: as endogenous patches with a global token, and as one exogenous variate token. Each
channel's global token cross-attends to all exogenous tokens (`TimeXer.py:85–112`). The
prior is added to both embeddings (`TimeXer.py:158–166`). `tAir`'s global token therefore
reads `iGlob`'s token together with `iGlob`'s prior.

**GRU** (`src/models/components/gru_forecaster.py:100–121`). Each value is embedded by a
shared `Linear(1 → d_v)`, the prior is added, and all channels are concatenated per time
step. The prior is constant over time and the GRU's first operation is affine, so the prior
adds one constant vector that the GRU bias can represent. Each channel also has its own
slot in the input, so position already gives identity.

**TCN** (`src/models/components/tcn_forecaster.py:208–232`). Same embedding and site as the
GRU, with dilated causal convolutions instead of a GRU. The constant offset folds into the
first convolution's bias, except at the start of the window, where causal zero padding
lets fewer taps see the constant. The receptive field is 61 steps, so the decoder sees
about the last 5 h of the 16 h lookback (`configs/model/tcn_forecaster.yaml:5–7`).

**Linear** (`src/models/components/linear_forecaster.py:89–112`). One `Linear` maps all
channels times all lags to the forecast. The prior is a per-channel gain,
`x ← x · exp(prior)`. The gain on `iGlob` rescales `iGlob`'s weights, which the model can
learn directly.

**Crossformer** (`TimeSeriesLibrary/models/Crossformer.py:94–96`). Two-stage attention:
across time inside each channel, then across channels through router vectors
(`layers/SelfAttention_Family.py:246–294`). The prior is added to every segment token right
after `enc_pos_embedding`, a free parameter of shape `(1, N, seg, d_model)`. A per-channel
constant folds into it. The note in `tslib_backbone.py` states that a test checks this to
1e-6.

**Transformer** (`layers/Embed.py:29–41`, `:127`). Each time step is one token built by a
`Conv1d` over all channels. The prior adds `Σ_n x[t, n] · prior_n` to the token. That term
is linear in the input with one weight vector per channel, the same form as the
convolution's free weights.

## Consequence for the next experiment

A change to the prior of a non-target channel, such as a new `FoI2` concept on `iGlob`, can
only move a target forecast in **iTransformer** and **TimeXer**. These two backbones carry
the question whether the content of the prior matters.
