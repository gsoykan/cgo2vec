"""Data layer for the CGO2Vec downstream tasks.

Turns Stage D's GreenLight simulation CSVs into windowed batches for the downstream
tasks, in both the ontology-naive and ontology-aware variants. The variants share this
layer exactly: the ontology enters only through the static per-channel concept ids,
never through the samples, so the two model variants see identical inputs.

Batch contract, channel-first so each variate is a token that can carry its own prior
(``N`` channels, ``L`` lookback, ``H`` horizon, ``M`` targets, ``F`` time features):

- forecasting  ``x (B, N, L)``, ``y (B, M, H + label_len)``, ``x_time (B, L, F)``,
               ``y_time (B, H, F)``
- imputation   ``x (B, N, L)`` with hidden entries zeroed, ``mask (B, N, L)`` bool
               (``True`` = observed), ``y (B, N, L)`` truth, ``x_time (B, L, F)``
- yield        ``x (B, N_in, L)``, ``y (B, M, 1)`` — the horizon is aggregated into one
               number per target, so the backbones' ``(B, M, H)`` contract still holds
               with ``H = 1``
- predicting   ``x`` and ``x_time`` only; no targets are required

A target need not be an input. ``targets`` entries absent from ``channels`` become
**target-only** channels: loaded, scaled and windowed with the rest, but sliced out of
``x``, so ``N_in`` is the number of inputs while ``channel_names`` covers both. That is
what lets the yield task predict the fruit harvest rate without ever showing it to the
model. For forecasting and imputation the set is empty and ``N_in == N``.

Concept ids are **not** in the batch. They are static for a run, so the datamodule
exposes them as ``concept_ids (N, R)`` int64 — the (Prop, FoI1, FoI2, Actuator) roles per channel,
see ``mapping.ROLES`` — and the LightningModule
reads them in its ``setup()`` from ``self.trainer.datamodule``. Feeding them to
:class:`~src.models.components.cgo2vec_lookup.CGO2VecLookup` yields ``(N, R, D_v)``,
which the model reduces over the role axis; ``-1`` marks an unmapped role and resolves
to a zero vector.

``greenlight_datamodule`` holds the split policy and the dataloaders; everything it
composes lives in ``components`` (see that package for the module list).
"""
