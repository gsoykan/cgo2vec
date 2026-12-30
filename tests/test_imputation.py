"""Tests for the imputation task: adapter, mask semantics, masked metrics, module, configs.

Laid out like ``test_forecasting.py`` and sharing its skip markers. The invariants that
carry the most weight, and why:

- **The aware model starts identical to the naive one.** The gate is zero-initialised, so
  any later divergence is the ontology rather than a different initialisation.
- **The loss scores only hidden entries.** Reconstructing what the model was handed is
  not the task, and a model rewarded for it would learn to copy.
- **``True`` means observed on both sides.** cgo2vec and Time-Series-Library agree on
  polarity, so the conversion is layout and dtype only. A future "polarity fix" would
  silently train every model on the complement of the intended missingness, so it is
  pinned here rather than left to a comment.
- **A fully missing channel is finite and not crushed.** Upstream divided by the observed
  count, which is zero for such a channel; that alone made whole-variate missingness
  unrunnable.
"""

import math
from pathlib import Path

import hydra
import numpy as np
import pytest
import rootutils
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, open_dict
from torch import nn

from src.data.components.datasets import ImputationDataset
from src.models.imputation_module import ImputationModule
from src.models.metrics import (
    MaskedChannelStats,
    compute_all_metrics,
    r2_per_target,
    rmse_per_target,
)

pytest.importorskip("einops", reason="needs: uv sync --extra tslib")
_TSLIB = pytest.mark.skipif(
    not (rootutils.find_root(indicator=".project-root") / "TimeSeriesLibrary" / "models").is_dir(),
    reason="needs: git submodule update --init --recursive",
)


from src.models.components.cgo2vec_lookup import CGO2VecLookup  # noqa: E402
from src.models.components.ontology_conditioner import OntologyConditioner  # noqa: E402
from src.models.components.tslib_backbone import TSLibImputer, prior_site  # noqa: E402

B, N, L, D = 3, 6, 48, 16
N_ENTITIES, DIM = 8, 12
PRIOR_MODELS = ["iTransformer", "PatchTST", "Crossformer", "DLinear"]
TSLIB_KW = {
    "d_model": D,
    "n_heads": 2,
    "e_layers": 1,
    "d_ff": 32,
    "factor": 1,
    "dropout": 0.0,
    "activation": "gelu",
    "top_k": 3,
    "num_kernels": 6,
    "patch_len": 8,
    "stride": 4,
    "seg_len": 12,
}


def _lookup(seed: int = 0) -> CGO2VecLookup:
    """A small frozen table with a zero padding row, as Stage B produces."""
    torch.manual_seed(seed)
    return CGO2VecLookup(
        torch.cat([torch.randn(N_ENTITIES, DIM), torch.zeros(1, DIM)]), padding_idx=N_ENTITIES
    )


def _conditioner(out_dim: int) -> OntologyConditioner:
    """The CGO branch at the width of a given site."""
    return OntologyConditioner(lookup=_lookup(), out_dim=out_dim, layer_norm=True)


def _concept_ids() -> torch.Tensor:
    """Two roles per channel; the last channel is deliberately unmapped."""
    return torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [-1, -1]], dtype=torch.long)


def _site_width(model_name: str) -> int:
    """Width the model's imputation prior site expects."""
    return {"d_model": D, "seq_len": L}[prior_site(model_name, "imputation")]


def _imputer(model_name: str, conditioner: nn.Module | None = None, seed: int = 7) -> TSLibImputer:
    """The submodule's model behind the imputation adapter, at a fixed initialisation."""
    torch.manual_seed(seed)
    return TSLibImputer(
        model_name,
        num_channels=N,
        lookback=L,
        horizon=1,
        n_time_features=4,
        conditioner=conditioner,
        **TSLIB_KW,
    ).eval()


def _batch(seed: int = 1, dead_channel: int | None = 2) -> dict[str, torch.Tensor]:
    """One batch in the datamodule's contract, optionally with a fully hidden channel."""
    torch.manual_seed(seed)
    y = torch.randn(B, N, L)
    mask = torch.rand(B, N, L) > 0.3
    if dead_channel is not None:
        mask[:, dead_channel, :] = False
    return {"x": y * mask, "mask": mask, "y": y, "x_time": torch.randn(B, L, 4)}


# ── A. adapter ────────────────────────────────────────────────────────────────
@_TSLIB
@pytest.mark.parametrize("model_name", [*PRIOR_MODELS, "TimesNet"])
def test_imputer_shape_contract(model_name: str) -> None:
    """(B, N, L) in, (B, N, L) out: every input channel is reconstructed."""
    batch = _batch()
    out = _imputer(model_name)(batch["x"], batch["mask"], x_time=batch["x_time"])
    assert out.shape == (B, N, L)


@_TSLIB
@pytest.mark.parametrize("model_name", PRIOR_MODELS)
def test_imputer_cgo_starts_identical_to_naive(model_name: str) -> None:
    """With the gate at zero the aware model is the naive one, exactly.

    This is what makes the comparison controlled: the two variants differ only in the
    conditioner, and at step 0 not even in their outputs.
    """
    batch = _batch()
    naive = _imputer(model_name)
    conditioner = _conditioner(_site_width(model_name))
    aware = _imputer(model_name, conditioner)
    a = naive(batch["x"], batch["mask"], x_time=batch["x_time"])
    b = aware(batch["x"], batch["mask"], x_time=batch["x_time"], concept_ids=_concept_ids())
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


@_TSLIB
@pytest.mark.parametrize("model_name", PRIOR_MODELS)
def test_imputer_prior_reaches_the_reconstruction(model_name: str) -> None:
    """Once the gate opens the prior changes the output, i.e. it is actually wired."""
    batch = _batch()
    conditioner = _conditioner(_site_width(model_name))
    aware = _imputer(model_name, conditioner)
    before = aware(batch["x"], batch["mask"], x_time=batch["x_time"], concept_ids=_concept_ids())
    with torch.no_grad():
        conditioner.alpha.fill_(1.0)
    after = aware(batch["x"], batch["mask"], x_time=batch["x_time"], concept_ids=_concept_ids())
    assert not torch.allclose(before, after)


@_TSLIB
def test_dlinear_imputation_prior_width_is_seq_len_not_pred_len() -> None:
    """DLinear's imputation site is lookback wide; a horizon-wide prior is refused.

    Their constructor sets ``self.pred_len = configs.seq_len`` under this task, so the
    forecasting registry entry names the wrong attribute and the adapter has to say so.
    """
    with pytest.raises(ValueError, match="must equal seq_len"):
        _imputer("DLinear", _conditioner(D))


@_TSLIB
def test_imputer_refuses_a_model_with_no_imputation_path() -> None:
    """TimeXer's forward returns None for this task, so it cannot be an imputer."""
    with pytest.raises(ValueError, match="no imputation"):
        TSLibImputer("TimeXer", num_channels=N, lookback=L, **TSLIB_KW)


@_TSLIB
def test_imputer_naive_only_model_refuses_a_conditioner() -> None:
    """TimesNet has no site in PRIOR_SITES, so an aware config must fail loudly."""
    with pytest.raises(ValueError, match="naive-only"):
        _imputer("TimesNet", _conditioner(D))


@_TSLIB
def test_imputer_rejects_target_indices() -> None:
    """``target_indices`` would be swallowed by **tslib_config and silently ignored."""
    with pytest.raises(ValueError, match="target_indices"):
        TSLibImputer("DLinear", num_channels=N, lookback=L, target_indices=[0])


@_TSLIB
def test_imputer_registry_cannot_outrun_the_fork() -> None:
    """A fork whose forward takes prior= but whose imputation does not must be caught.

    All six conditionable models already accept ``prior`` on ``forward`` for the
    forecasting work, so checking ``forward`` alone would let an aware config through
    and train a naive model without saying anything.
    """

    class Stub(nn.Module):
        def __init__(self, configs, **kwargs) -> None:
            super().__init__()
            self.lin = nn.Linear(configs.seq_len, configs.seq_len)

        def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
            return x_enc

        def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, prior=None):
            return x_enc

    import src.models.components.tslib_backbone as backbone

    original = backbone.load_tslib_model_class
    backbone.load_tslib_model_class = lambda name: Stub
    try:
        with pytest.raises(RuntimeError, match="imputation does not accept prior"):
            TSLibImputer("DLinear", num_channels=N, lookback=L, conditioner=_conditioner(L))
    finally:
        backbone.load_tslib_model_class = original


@_TSLIB
def test_imputer_rejects_mismatched_shapes() -> None:
    """A mask that does not line up with x is a configuration error, not a broadcast."""
    batch = _batch()
    net = _imputer("DLinear")
    with pytest.raises(ValueError, match="mask"):
        net(batch["x"], batch["mask"][:, :, :10])
    with pytest.raises(ValueError, match="Expected"):
        net(batch["x"][:, :, :10], batch["mask"][:, :, :10])


# ── B. mask semantics ─────────────────────────────────────────────────────────
@_TSLIB
def test_observed_mask_maps_to_tslib_remained() -> None:
    """``True`` here and ``1`` there both mean observed: layout and dtype change, not sense.

    Pinned because the inverse is invisible at runtime — every model would still train,
    on the complement of the intended missingness.
    """
    batch = _batch()
    net = _imputer("iTransformer")
    seen: dict[str, torch.Tensor] = {}
    original = net.net.imputation

    def spy(x_enc, x_mark_enc, x_dec, x_mark_dec, mask, prior=None):
        seen["mask"] = mask.clone()
        return original(x_enc, x_mark_enc, x_dec, x_mark_dec, mask, prior=prior)

    net.net.imputation = spy
    net(batch["x"], batch["mask"], x_time=batch["x_time"])

    got = seen["mask"]
    assert got.shape == (B, L, N), "their models take (B, L, N)"
    assert got.is_floating_point(), "their mask arithmetic compares against 1 and 0"
    torch.testing.assert_close(got, batch["mask"].transpose(1, 2).float())


@_TSLIB
@pytest.mark.parametrize("model_name", ["iTransformer", "PatchTST", "TimesNet"])
def test_fully_missing_channel_does_not_produce_nan(model_name: str) -> None:
    """A channel with no observation must not divide the instance statistics by zero.

    Upstream computed ``sum(x) / sum(mask == 1)`` over the time axis, which is 0/0 for
    such a channel and NaNs the whole batch. At 18 channels and rate 0.2 the probability
    of at least one fully hidden channel per window is 0.982, so this was not an edge case.
    """
    batch = _batch(dead_channel=2)
    out = _imputer(model_name)(batch["x"], batch["mask"], x_time=batch["x_time"])
    assert torch.isfinite(out).all()


@_TSLIB
@pytest.mark.parametrize("model_name", ["iTransformer", "PatchTST"])
def test_fully_missing_channel_is_not_crushed(model_name: str) -> None:
    """Its reconstruction stays on the same scale as an observed channel's.

    Mask-unaware statistics give a fully hidden channel ``stdev = sqrt(1e-5) ~ 0.00316``,
    so de-normalisation multiplies the head's output by that and the channel collapses to
    the normalised zero, which under this project's fixed-bounds scaling is the channel's
    physical *lower bound* (-20 degC for tAir). The measured magnitude ratio was ~1/300
    before the fix and 0.6 to 1.2 after, so 50x is a deliberately loose bound on a large
    effect rather than a tuned threshold.
    """
    batch = _batch(dead_channel=2)
    out = _imputer(model_name)(batch["x"], batch["mask"], x_time=batch["x_time"])
    hidden_mag = out[:, 2].abs().mean().item()
    observed_mag = out[:, 0].abs().mean().item()
    assert 1 / 50 < hidden_mag / max(observed_mag, 1e-12) < 50


@_TSLIB
def test_hidden_fill_learned_carries_the_missingness_in_band() -> None:
    """The learned missing value must actually reach the fork.

    The fork's imputation paths re-zero masked positions (``masked_fill(mask == 0, 0)``),
    so a filled input only survives when the adapter hands the fork an all-observed
    mask. Pinned by gradient: if the token were wiped, its gradient would be zero.
    """
    torch.manual_seed(7)
    net = TSLibImputer(
        "iTransformer",
        num_channels=N,
        lookback=L,
        horizon=1,
        n_time_features=4,
        hidden_fill="learned",
        **TSLIB_KW,
    )
    assert net.missing_value.shape == (N,)
    batch = _batch(dead_channel=2)
    out = net(batch["x"], batch["mask"], x_time=batch["x_time"])
    out.sum().backward()
    assert net.missing_value.grad is not None
    assert net.missing_value.grad.abs().sum() > 0, "the token never reached the fork"


@_TSLIB
def test_hidden_fill_keep_passes_the_input_through_unzeroed() -> None:
    """With ``keep``, what the dataset filled is what the fork computes on.

    Under the default ``zero`` mode the fork's ``masked_fill(mask == 0, 0)`` wipes the
    hidden *values* — they only reach the model through the mean statistic, which sums
    them first. So the pin is sum-preserving: redistribute mass between two hidden
    positions and the zero-mode output cannot move, while the keep-mode output must.
    """
    batch = _batch(dead_channel=2)
    filled = batch["x"].clone()
    filled[:, 2, 0] += 1.0  # channel 2 is fully hidden; the per-channel sum is
    filled[:, 2, 1] -= 1.0  # preserved, so the fork's mean statistic cannot move.

    zero_net = _imputer("iTransformer")
    torch.testing.assert_close(
        zero_net(batch["x"], batch["mask"], x_time=batch["x_time"]),
        zero_net(filled, batch["mask"], x_time=batch["x_time"]),
    )

    torch.manual_seed(7)
    keep_net = TSLibImputer(
        "iTransformer",
        num_channels=N,
        lookback=L,
        horizon=1,
        n_time_features=4,
        hidden_fill="keep",
        **TSLIB_KW,
    ).eval()
    assert not torch.allclose(
        keep_net(batch["x"], batch["mask"], x_time=batch["x_time"]),
        keep_net(filled, batch["mask"], x_time=batch["x_time"]),
    )


@_TSLIB
def test_hidden_fill_rejects_an_unknown_mode() -> None:
    """A typo must fail at construction, not silently train the default arm."""
    with pytest.raises(ValueError, match="hidden_fill"):
        TSLibImputer(
            "iTransformer",
            num_channels=N,
            lookback=L,
            horizon=1,
            hidden_fill="nope",
            **TSLIB_KW,
        )


# ── the diagnostic probe ──────────────────────────────────────────────────────
def test_linear_probe_shape_contract_and_self_exclusion() -> None:
    """The probe speaks the imputer contract and cannot read its own target channel.

    The ridge it re-expresses regresses on the *other* channels; if the probe could see
    the target's own (observed) values it would copy them and stop being the ridge.
    """
    from src.models.components.linear_imputer import LinearImputer

    torch.manual_seed(0)
    probe = LinearImputer(num_channels=N, lookback=L, n_time_features=4)
    batch = _batch(dead_channel=None)
    out = probe(batch["x"], batch["mask"], x_time=batch["x_time"])
    assert out.shape == (B, N, L)

    poked = batch["x"].clone()
    poked[:, 3] += 100.0
    out2 = probe(poked, batch["mask"], x_time=batch["x_time"])
    torch.testing.assert_close(out2[:, 3], out[:, 3])  # own channel: unchanged
    assert not torch.allclose(out2[:, 0], out[:, 0])  # siblings: moved

    with pytest.raises(ValueError, match="no conditioner"):
        LinearImputer(num_channels=N, lookback=L, conditioner=nn.Identity())


# ── the mask generator ────────────────────────────────────────────────────────
def _dataset(tmp_path: Path, **kwargs) -> ImputationDataset:
    """An ImputationDataset over a small synthetic series."""
    from src.data.components.loader import load_series
    from src.data.components.windowing import WindowSpec
    from tests.test_data import CHANNELS, START, _write_csv

    csv = _write_csv(tmp_path / "s.csv", 200, CHANNELS)
    return ImputationDataset(
        series=[load_series(csv, CHANNELS, start_date=START)],
        channels=CHANNELS,
        spec=WindowSpec(lookback=24, horizon=1),
        **kwargs,
    )


def test_loco_hides_exactly_one_channel_and_cycles(tmp_path: Path) -> None:
    """Every window loses one droppable channel, and the cycle is balanced by index."""
    ds = _dataset(tmp_path, missing_pattern="loco")
    n_drop = len(ds.droppable)
    dropped = []
    for i in range(3 * n_drop):
        hidden = ~ds._mask(i, len(ds.channels), 24)
        rows = np.flatnonzero(hidden.all(axis=1))
        assert rows.size == 1, f"window {i} hid {rows.size} channels"
        assert hidden.sum() == 24, "only that channel is hidden"
        dropped.append(int(rows[0]))
    assert sorted(set(dropped)) == sorted(ds.droppable.tolist())
    # Balanced: three passes over the cycle means three windows per channel.
    assert all(dropped.count(c) == 3 for c in set(dropped))


def test_always_observed_channels_are_never_hidden(tmp_path: Path) -> None:
    """Pinned channels stay observed under every pattern, and the rate still means the same."""
    pinned = (ds_channels := _dataset(tmp_path).channels)[:2]
    for pattern in ("point", "block", "channel", "loco"):
        ds = _dataset(tmp_path, missing_pattern=pattern, missing_rate=0.25, always_observed=pinned)
        idx = [ds_channels.index(c) for c in pinned]
        hidden_over_droppable = []
        for i in range(40):
            hidden = ~ds._mask(i, len(ds_channels), 24)
            assert not hidden[idx].any(), f"{pattern} hid a pinned channel"
            hidden_over_droppable.append(hidden[ds.droppable].mean())
        if pattern in ("point", "channel"):
            # The rate is measured over the droppable set, so pinning does not move it.
            assert 0.15 < float(np.mean(hidden_over_droppable)) < 0.35


def test_always_observed_rejects_unknown_and_exhaustive_sets(tmp_path: Path) -> None:
    """A typo, or pinning everything, has to fail rather than silently hide nothing."""
    with pytest.raises(ValueError, match="not inputs"):
        _dataset(tmp_path, always_observed=("nope",))
    with pytest.raises(ValueError, match="every input channel"):
        _dataset(tmp_path, always_observed=_dataset(tmp_path).channels)


def test_block_gaps_reach_the_window_edges(tmp_path: Path) -> None:
    """An edge cell is about as likely to be hidden as a central one.

    Confining gap starts to ``[0, L - block_len]`` made the first cell 10 to 80 times
    less likely to be hidden than the middle one, which excluded the hardest case: a gap
    with only one observed neighbour, needing extrapolation rather than interpolation.
    """
    ds = _dataset(tmp_path, missing_pattern="block", missing_rate=0.2, block_len=12)
    hidden = np.mean([~ds._mask(i, len(ds.channels), 24) for i in range(2000)], axis=0)
    edge, centre = hidden[:, 0].mean(), hidden[:, 12].mean()
    assert 0.6 < edge / centre < 1.6, f"edge {edge:.3f} vs centre {centre:.3f}"


@pytest.mark.parametrize("rate", [0.1, 0.2, 0.4])
def test_block_realised_rate_tracks_the_nominal_one(tmp_path: Path, rate: float) -> None:
    """Overlap between gaps is corrected for, so a sweep axis means what it says."""
    ds = _dataset(tmp_path, missing_pattern="block", missing_rate=rate, block_len=8)
    realised = float(np.mean([(~ds._mask(i, len(ds.channels), 24)).mean() for i in range(1500)]))
    assert abs(realised - rate) < 0.05, f"nominal {rate}, realised {realised:.4f}"


def test_resampling_moves_only_the_marked_windows(tmp_path: Path) -> None:
    """Per-epoch resampling must never touch an eval mask.

    The chronological split's three subsets view one dataset, so an unconditional epoch
    seed would silently unfreeze the val/test masks every classical bar was measured on.
    Only windows marked as train move,
    and epoch 0 keeps the legacy ``(seed, idx)`` draw everywhere.
    """
    ds = _dataset(tmp_path, missing_pattern="block", missing_rate=0.2, block_len=8)
    frozen = {i: ds._mask(i, len(ds.channels), 24).copy() for i in range(20)}

    ds.set_resample_indices(range(10))  # "train" = the first ten windows
    for i in range(20):  # epoch 0: everything still byte-identical
        np.testing.assert_array_equal(ds._mask(i, len(ds.channels), 24), frozen[i])

    ds.set_epoch(3)
    moved = [
        i for i in range(10) if not np.array_equal(ds._mask(i, len(ds.channels), 24), frozen[i])
    ]
    assert len(moved) >= 8, f"train masks barely moved at epoch 3: {moved}"
    for i in range(10, 20):  # "eval" windows: frozen whatever the epoch
        np.testing.assert_array_equal(ds._mask(i, len(ds.channels), 24), frozen[i])


def test_resampling_rotates_the_loco_channel(tmp_path: Path) -> None:
    """Under loco the epoch rotates which channel a training window hides.

    loco draws nothing from the generator, so without the rotation a training window
    would show the model the same hidden channel for the whole run and per-epoch
    reseeding would change nothing. The rotation keeps the per-epoch table balanced.
    """
    ds = _dataset(tmp_path, missing_pattern="loco")
    ds.set_resample_indices(range(len(ds)))
    n_drop = len(ds.droppable)

    seen = set()
    for epoch in range(n_drop):
        ds.set_epoch(epoch)
        hidden = ~ds._mask(0, len(ds.channels), 24)
        seen.add(int(np.flatnonzero(hidden.all(axis=1))[0]))
    assert seen == set(ds.droppable.tolist()), "one window must cycle every droppable channel"

    ds.set_epoch(2)  # balance within one epoch is preserved by the shift
    dropped = [
        int(np.flatnonzero((~ds._mask(i, len(ds.channels), 24)).all(axis=1))[0])
        for i in range(2 * n_drop)
    ]
    assert all(dropped.count(c) == 2 for c in set(dropped))


def test_interp_fill_matches_the_bar_semantics(tmp_path: Path) -> None:
    """``fill='interp'`` is the ridge's information diet, not a new convention.

    Partially hidden channels are two-sided linearly interpolated with held endpoints
    (``np.interp``), a fully hidden channel gets the train diurnal mean — exactly the
    substitution ``scripts/imputation_baselines.py`` makes for the ridge's regressors.
    ``y`` and ``mask`` are untouched: only what the model sees changes.
    """
    ds = _dataset(tmp_path, missing_pattern="channel", missing_rate=0.4, fill="interp")
    ds.fit_diurnal(range(min(len(ds), 30)))

    idx = next(
        i
        for i in range(len(ds))
        if (~ds._mask(i, len(ds.channels), 24)).all(axis=1).any()
    )
    sample = ds[idx]
    x, mask, y = sample["x"].numpy(), sample["mask"].numpy(), sample["y"].numpy()
    np.testing.assert_array_equal(x[mask], y[mask])  # observed entries untouched

    t = np.arange(24)
    for c in range(len(ds.channels)):
        o = mask[c]
        if o.all():
            continue
        if o.any():
            np.testing.assert_allclose(x[c], np.interp(t, t[o], y[c][o]), atol=1e-6)
        else:  # hidden outright: the diurnal fallback, never zeros
            series, start, lo_end, _ = ds._bounds(idx)
            np.testing.assert_allclose(
                x[c], ds._diurnal[c][ds._tod(series, start, lo_end)], atol=1e-6
            )


def test_interp_fill_refuses_to_run_unconfigured(tmp_path: Path) -> None:
    """Sampling before the diurnal table is fit must fail loudly, not fill garbage."""
    ds = _dataset(tmp_path, missing_pattern="channel", missing_rate=0.9, fill="interp")
    idx = next(
        i
        for i in range(len(ds))
        if (~ds._mask(i, len(ds.channels), 24)).all(axis=1).any()
    )
    with pytest.raises(RuntimeError, match="fit_diurnal"):
        _ = ds[idx]
    with pytest.raises(ValueError, match="fill must be one of"):
        _dataset(tmp_path, fill="nope")


# ── C. masked metrics ─────────────────────────────────────────────────────────
def _metric_batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predictions, targets and a scoring mask."""
    torch.manual_seed(seed)
    targets = torch.randn(8, 4, 12)
    return targets + 0.1 * torch.randn(8, 4, 12), targets, torch.rand(8, 4, 12) > 0.5


def test_unmasked_metrics_are_unchanged() -> None:
    """``where=None`` reproduces the pre-existing formula exactly, so forecasting is safe."""
    preds, targets, _ = _metric_batch()
    expected = torch.sqrt(((preds - targets) ** 2).mean(dim=(0, 2)))
    torch.testing.assert_close(rmse_per_target(preds, targets), expected)


def test_masked_rmse_matches_boolean_indexing() -> None:
    """Agrees with TimeSeriesLibrary's ``metric(preds[masks == 0], trues[masks == 0])``."""
    preds, targets, where = _metric_batch()
    manual = torch.stack(
        [
            torch.sqrt(((preds[:, c] - targets[:, c]) ** 2)[where[:, c]].mean())
            for c in range(targets.shape[1])
        ]
    )
    torch.testing.assert_close(rmse_per_target(preds, targets, where), manual)


def test_masked_metrics_ignore_unscored_entries() -> None:
    """Perturbing entries outside the mask cannot move the number."""
    preds, targets, where = _metric_batch()
    perturbed = preds.clone()
    perturbed[~where] = 1e3
    torch.testing.assert_close(
        rmse_per_target(preds, targets, where), rmse_per_target(perturbed, targets, where)
    )


def test_channel_with_no_scored_entry_is_nan_and_does_not_poison_the_mean() -> None:
    """Whole-channel missingness makes this a normal batch, not an edge case."""
    preds, targets, where = _metric_batch()
    where[:, 1, :] = False
    metrics = compute_all_metrics(preds, targets, [f"c{i}" for i in range(4)], where=where)
    assert math.isnan(metrics["rmse/c1"])
    assert math.isfinite(metrics["rmse/mean"])


def test_masked_channel_stats_match_the_functional_metrics() -> None:
    """Streaming sufficient statistics equal the metric over the concatenated epoch."""
    stats = MaskedChannelStats(4)
    chunks = [_metric_batch(seed) for seed in range(3)]
    for preds, targets, where in chunks:
        stats.update(preds, targets, where)
    out = stats.compute()
    all_p = torch.cat([c[0] for c in chunks])
    all_t = torch.cat([c[1] for c in chunks])
    all_w = torch.cat([c[2] for c in chunks])
    torch.testing.assert_close(
        out["rmse"].float(), rmse_per_target(all_p, all_t, all_w), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        out["r2"].float(), r2_per_target(all_p, all_t, all_w), atol=1e-4, rtol=0
    )


# ── D. LightningModule ────────────────────────────────────────────────────────
class _ConstantNet(nn.Module):
    """A backbone whose output is set by the test, so the loss can be probed directly."""

    def __init__(self, out: torch.Tensor) -> None:
        super().__init__()
        self.out = out
        self.num_channels = N
        self.is_ontology_aware = False
        self.conditioner = None

    def forward(self, x, mask, x_time=None, concept_ids=None) -> torch.Tensor:
        """Ignore the input and return the fixed reconstruction."""
        return self.out


def _module(net: nn.Module) -> ImputationModule:
    """A module wired past ``setup``, which needs a Trainer."""
    module = ImputationModule(net=net, optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
    module.channel_names = [f"c{i}" for i in range(N)]
    module._scored_index = list(range(N))
    return module


def test_loss_is_computed_on_hidden_entries_only() -> None:
    """The single most important behavioural invariant of the task.

    A loss that also scored observed entries would reward copying the input, which is
    free, over reconstructing what is missing, which is the task.
    """
    batch = _batch()
    base = torch.randn(B, N, L)
    module = _module(_ConstantNet(base))
    loss, *_ = module.model_step(batch)

    module.net.out = base.clone().masked_fill(batch["mask"], 1e3)
    torch.testing.assert_close(module.model_step(batch)[0], loss)

    module.net.out = base.clone().masked_fill(~batch["mask"], 1e3)
    assert not torch.allclose(module.model_step(batch)[0], loss)


def test_loss_equals_the_mean_over_channels_of_per_channel_masked_mse() -> None:
    """The weighted-sum form is arithmetically the per-channel masked mean, averaged.

    Per channel, not pooled: pooled with one global denominator, a channel's gradient
    weight would be its hidden-entry share of the batch and its span in the hardcoded
    ``DOMAIN_BOUNDS`` table — both arbitrary. Every channel with at least one hidden
    entry weighs in equally.
    """
    batch = _batch()
    base = torch.randn(B, N, L)
    loss, *_ = _module(_ConstantNet(base)).model_step(batch)
    hidden = ~batch["mask"]
    manual = torch.stack(
        [((base[:, c] - batch["y"][:, c]) ** 2)[hidden[:, c]].mean() for c in range(N)]
    ).mean()
    torch.testing.assert_close(loss, manual, atol=1e-5, rtol=0)


def test_loss_is_confined_to_the_scored_channels() -> None:
    """With the scored mask set, a non-scored channel cannot move the loss.

    The headline never averages over those channels, so letting them pull gradient
    would spend capacity on rows no comparison reads.
    """
    batch = _batch()
    base = torch.randn(B, N, L)
    module = _module(_ConstantNet(base))
    scored = [0, 1, 3]
    module._scored_index = scored
    mask = torch.zeros(N)
    mask[scored] = 1.0
    module.loss_mask = mask
    loss, *_ = module.model_step(batch)

    perturbed = base.clone()
    perturbed[:, 4] = 1e3  # not scored: must not move the loss
    module.net.out = perturbed
    torch.testing.assert_close(module.model_step(batch)[0], loss)

    perturbed = base.clone()
    perturbed[:, 1] = 1e3  # scored: must move it
    module.net.out = perturbed
    assert not torch.allclose(module.model_step(batch)[0], loss)


def test_scored_channels_must_be_inputs() -> None:
    """A typo in scored_channels has to fail rather than silently score nothing."""
    module = ImputationModule(
        net=_ConstantNet(torch.zeros(B, N, L)),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        scored_channels=["not_a_channel"],
    )
    module.channel_names = [f"c{i}" for i in range(N)]
    with pytest.raises(ValueError, match="not input channels"):
        module._resolve_scored()


def test_physical_conversion_matches_hand_calculation() -> None:
    """A normalised error reads back as the channel's physical error."""
    module = _module(_ConstantNet(torch.zeros(B, N, L)))
    module.norm_lo = torch.full((N,), -20.0)
    module.norm_span = torch.full((N,), 60.0)
    normalised = torch.full((1, N, 1), 0.5)
    torch.testing.assert_close(module._to_physical(normalised), torch.full((1, N, 1), 10.0))


# ── E. configs ────────────────────────────────────────────────────────────────
MODEL_CONFIGS = [
    "itransformer_imputer",
    "patchtst_imputer",
    "crossformer_imputer",
    "dlinear_imputer",
    "timesnet_imputer",
    "linear_imputer",
]
PAIR_STEMS = ["itransformer_imputer", "patchtst_imputer", "crossformer_imputer", "dlinear_imputer"]
EXPERIMENTS = [
    "imp_itransformer_naive",
    "imp_itransformer_cgo",
    "imp_patchtst_naive",
    "imp_patchtst_cgo",
    "imp_patchtst_ctrl",
    "imp_crossformer_naive",
    "imp_crossformer_cgo",
    "imp_dlinear_naive",
    "imp_dlinear_cgo",
    "imp_timesnet",
    "imp_channel_itransformer_naive",
    "imp_channel_itransformer_cgo",
    "imp_channel_patchtst_naive",
    "imp_channel_patchtst_cgo",
    "imp_channel_patchtst_ctrl",
    "imp_block_itransformer_naive",
    "imp_block_itransformer_ctrl",
    "imp_block_itransformer_cgo",
    "imp_block_patchtst_naive",
    "imp_block_patchtst_cgo",
    "imp_block_patchtst_ctrl",
    "imp_linear_probe",
    "imp_itransformer_maskfeat",
    "imp_itransformer_interpfill",
    "imp_full_itransformer_naive",
    "imp_full_itransformer_ctrl",
    "imp_full_itransformer_cgo",
]
EXPERIMENT_PAIRS = [
    "imp_itransformer",
    "imp_patchtst",
    "imp_crossformer",
    "imp_dlinear",
    "imp_channel_itransformer",
    "imp_channel_patchtst",
    "imp_block_itransformer",
    "imp_block_patchtst",
    "imp_full_itransformer",
]


@_TSLIB
@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_imputation_model_config_composes(name: str) -> None:
    """Each imputation model config composes and instantiates, naive by default."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"model={name}"])
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.model._target_ == "src.models.imputation_module.ImputationModule"
        module = hydra.utils.instantiate(cfg.model)
        assert isinstance(module, ImputationModule)
        assert module.net.is_ontology_aware is False
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("stem", PAIR_STEMS)
def test_cgo_imputer_config_is_the_naive_one_plus_a_conditioner(stem: str) -> None:
    """The aware config differs from the naive one only in net.conditioner."""
    with initialize(version_base="1.3", config_path="../configs"):
        naive = compose(config_name="train.yaml", overrides=[f"model={stem}"]).model
        aware = compose(config_name="train.yaml", overrides=[f"model={stem}_cgo"]).model
        assert naive.net.conditioner is None
        assert aware.net.conditioner is not None
        assert aware.net.conditioner.gate_init == 0.0
        differing = {k for k in naive.net if k != "conditioner" and naive.net[k] != aware.net[k]}
        assert not differing, f"aware config diverges beyond the conditioner: {differing}"
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_imputation_experiment_composes_with_the_task_geometry(name: str) -> None:
    """Imputation geometry, not forecasting geometry: the window is the output."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={name}"])
        assert cfg.data.task == "imputation"
        assert cfg.model._target_ == "src.models.imputation_module.ImputationModule"
        assert cfg.model.net.lookback == cfg.data.lookback
        assert "target_indices" not in cfg.model.net
        # Nothing may be both pinned observed and scored, or the headline would average
        # over channels that were never hidden.
        assert not set(cfg.data.scored_channels) & set(cfg.data.always_observed)
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("stem", EXPERIMENT_PAIRS)
def test_imputation_experiment_pair_differs_only_in_the_model(stem: str) -> None:
    """Data, regime, split, seed and epoch budget must match across an arm pair."""
    with initialize(version_base="1.3", config_path="../configs"):
        naive = compose(config_name="train.yaml", overrides=[f"experiment={stem}_naive"])
        aware = compose(config_name="train.yaml", overrides=[f"experiment={stem}_cgo"])
        for section in ("data", "trainer", "callbacks"):
            assert OmegaConf.to_container(naive[section]) == OmegaConf.to_container(
                aware[section]
            ), f"{stem}: the pair diverges in {section}"
        assert naive.seed == aware.seed
        assert naive.model.net.conditioner is None
        assert aware.model.net.conditioner is not None
        assert aware.model.net.conditioner.gate_init == 0.0
    GlobalHydra.instance().clear()
