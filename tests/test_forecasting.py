"""Tests for the forecasting models and the ontology conditioning branch.

Everything runs on synthetic tensors and a tiny synthetic embedding table, so nothing
depends on the gitignored corpus or on Stage B artifacts.
"""

from pathlib import Path

import hydra
import pandas as pd
import pytest
import rootutils
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, open_dict

from src.data.components.loader import N_TIME_FEATURES
from src.data.components.normalization import ChannelNormalizer
from src.models.components.cgo2vec_lookup import CGO2VecLookup
from src.models.components.channel_prior import LearnedChannelPrior
from src.models.components.gru_forecaster import GRUForecaster
from src.models.components.linear_forecaster import LinearForecaster
from src.models.components.ontology_conditioner import OntologyConditioner
from src.models.components.tcn_forecaster import TCNForecaster
from src.models.components.tslib_backbone import (
    TSLibBackbone,
    TSLibImputer,
    TSLibYieldRegressor,
    freq_code_for,
)
from src.models.forecasting_module import ForecastingModule
from src.models.metrics import compute_all_metrics, rmse_per_target, rrmse_per_target

N_CHANNELS, LOOKBACK, HORIZON, BATCH = 6, 12, 4, 3
TARGETS = [0, 2, 4]
N_ENTITIES, DIM = 5, 7


def _lookup(seed: int = 0) -> CGO2VecLookup:
    """A tiny frozen table with a zero padding row, mirroring the real artifact."""
    torch.manual_seed(seed)
    weight = torch.cat([torch.randn(N_ENTITIES, DIM), torch.zeros(1, DIM)])
    return CGO2VecLookup(weight, padding_idx=N_ENTITIES)


def _concept_ids() -> torch.Tensor:
    """Two roles per channel; the last channel is deliberately unmapped."""
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [0, 4], [-1, -1]], dtype=torch.long)
    assert ids.shape == (N_CHANNELS, 2)
    return ids


def _conditioner(value_dim: int = 4, **kwargs) -> OntologyConditioner:
    """A conditioner over the tiny table."""
    return OntologyConditioner(lookup=_lookup(), out_dim=value_dim, **kwargs)


def _gru(conditioner: OntologyConditioner | None = None, value_dim: int = 4) -> GRUForecaster:
    """A small GRU forecaster, ontology-aware when a conditioner is given."""
    return GRUForecaster(
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        horizon=HORIZON,
        value_dim=value_dim,
        d_model=16,
        decoder_hidden=16,
        n_time_features=0,
        conditioner=conditioner,
    )


def _x() -> torch.Tensor:
    """A deterministic input window."""
    torch.manual_seed(123)
    return torch.randn(BATCH, N_CHANNELS, LOOKBACK)


# ── conditioner ───────────────────────────────────────────────────────────────
def test_conditioner_shape_and_gate() -> None:
    """The prior is one vector per channel, and starts at exactly zero."""
    cond = _conditioner()
    prior = cond(_concept_ids())
    assert prior.shape == (N_CHANNELS, 4)
    assert torch.all(prior == 0.0), "a zero-init gate must produce a zero prior"
    assert cond.alpha.item() == 0.0


def test_conditioner_nonzero_once_gate_opens() -> None:
    """With a non-zero gate the prior is non-zero, except where unmapped."""
    cond = _conditioner(gate_init=1.0)
    prior = cond(_concept_ids())
    assert not torch.all(prior == 0.0)
    # The unmapped channel resolves to the zero padding row, and LayerNorm of a zero
    # vector is zero (beta is zero-initialised), so its prior stays zero.
    assert torch.allclose(prior[-1], torch.zeros(4), atol=1e-6)


def test_conditioner_is_deterministic() -> None:
    """The same ids give the same prior; it is a pure function of the table."""
    cond = _conditioner(gate_init=0.5)
    ids = _concept_ids()
    torch.testing.assert_close(cond(ids), cond(ids))


def test_conditioner_rejects_bad_reduction() -> None:
    """An unknown role reduction fails at construction."""
    with pytest.raises(ValueError, match="role_reduction"):
        _conditioner(role_reduction="median")


def test_role_reduction_modes_differ() -> None:
    """sum and mean are genuinely different reductions over the role axis."""
    ids = _concept_ids()
    a, b = (
        _conditioner(gate_init=1.0, role_reduction="sum"),
        _conditioner(gate_init=1.0, role_reduction="mean"),
    )
    b.load_state_dict(a.state_dict())  # same projection, so only the reduction differs
    assert not torch.allclose(a(ids), b(ids))


# ── backbones ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("aware", [False, True])
def test_gru_shape_contract(aware: bool) -> None:
    """(B, N, L) -> (B, M, H) for both variants."""
    net = _gru(_conditioner() if aware else None)
    out = net(_x(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


def test_linear_shape_contract() -> None:
    """The baseline honours the same contract and ignores the extras."""
    net = LinearForecaster(N_CHANNELS, TARGETS, LOOKBACK, HORIZON)
    out = net(_x(), x_time=None, y_time=None, concept_ids=_concept_ids())
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is False


def _linear_gain_conditioner(out_dim: int = 1, **kwargs) -> OntologyConditioner:
    """A gain conditioner; LayerNorm is off because scalar priors cannot use it."""
    return OntologyConditioner(_lookup(), out_dim=out_dim, layer_norm=False, **kwargs)


@pytest.mark.parametrize("out_dim", [1, LOOKBACK])
def test_linear_cgo_shape_contract(out_dim: int) -> None:
    """Both gain layouts honour the contract: one per channel, or one per lag."""
    net = LinearForecaster(
        N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=_linear_gain_conditioner(out_dim)
    )
    assert net.is_ontology_aware is True
    assert net(_x(), concept_ids=_concept_ids()).shape == (BATCH, len(TARGETS), HORIZON)


def test_linear_cgo_starts_identical_to_naive() -> None:
    """A zero gate means a gain of exactly 1, so the aware floor starts at the naive one."""
    net = LinearForecaster(
        N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=_linear_gain_conditioner()
    )
    net.eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


def test_linear_cgo_rejects_mismatched_gain_width() -> None:
    """A conditioner that fits neither gain layout is a configuration error."""
    with pytest.raises(ValueError, match="out_dim must be 1"):
        LinearForecaster(
            N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=_linear_gain_conditioner(3)
        )


def test_linear_cgo_requires_concept_ids() -> None:
    """Conditioning with no ids is a silent no-op, so it must fail instead."""
    net = LinearForecaster(
        N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=_linear_gain_conditioner()
    )
    with pytest.raises(ValueError, match="no concept_ids"):
        net(_x())


def test_conditioner_concat_keeps_roles_apart() -> None:
    """``concat`` sees the roles separately: swapping them changes the prior, unlike ``sum``."""
    ids = _concept_ids()
    swapped = ids.flip(-1)
    with torch.no_grad():
        summed = _conditioner(role_reduction="sum", gate_init=1.0)
        torch.testing.assert_close(summed(ids), summed(swapped))
        cat = _conditioner(role_reduction="concat", gate_init=1.0, n_roles=2)
        assert cat.project.in_features == 2 * DIM
        out = cat(ids)
        assert out.shape == (N_CHANNELS, 4)
        assert not torch.allclose(out, cat(swapped))
        torch.testing.assert_close(out[-1], torch.zeros(4))  # unmapped stays zero


def test_conditioner_concat_checks_role_count() -> None:
    """A concat projection sized for one mapping refuses ids of another width."""
    cat = _conditioner(role_reduction="concat", n_roles=3)
    with pytest.raises(ValueError, match="built for 3 roles"):
        cat(_concept_ids())


def test_conditioner_center_removes_shared_direction() -> None:
    """Centred rows are unit norm, share less of one direction, and keep unmapped rows zero."""
    from src.models.components.ontology_conditioner import center_rows

    ids = _concept_ids()
    has = (ids >= 0).any(dim=-1, keepdim=True)
    pooled = _lookup()(ids).sum(dim=-2)
    c = center_rows(pooled, has)
    live = has.squeeze(-1)
    torch.testing.assert_close(c[live].norm(dim=-1), torch.ones(int(live.sum())))
    torch.testing.assert_close(c[~live], torch.zeros(1, DIM))
    # the shared direction (the mean of the unit rows) is weaker after centring
    unit = pooled[live] / pooled[live].norm(dim=-1, keepdim=True)
    assert c[live].mean(dim=0).norm() < unit.mean(dim=0).norm()
    # the flag is wired into forward and leaves the unmapped channel at exactly zero
    with torch.no_grad():
        out = _conditioner(center=True, gate_init=1.0)(ids)
    torch.testing.assert_close(out[-1], torch.zeros(4))
    assert not torch.allclose(out, _conditioner(center=False, gate_init=1.0)(ids))


def test_scalar_prior_rejects_layer_norm() -> None:
    """LayerNorm over one feature is identically zero, which would kill the prior."""
    with pytest.raises(ValueError, match="zeroes the prior"):
        OntologyConditioner(_lookup(), out_dim=1, layer_norm=True)


def test_linear_cgo_gain_is_one_for_unmapped_channels() -> None:
    """An unmapped channel keeps its raw values however open the gate is."""
    cond = _linear_gain_conditioner(gate_init=1.0)
    net = LinearForecaster(N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=cond)
    with torch.no_grad():
        gain = torch.exp(cond(_concept_ids()))
    assert gain[-1].item() == 1.0
    assert gain[0].item() != 1.0
    assert net.is_ontology_aware


def test_gru_uses_time_features() -> None:
    """Time features are concatenated when configured."""
    net = GRUForecaster(
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        horizon=HORIZON,
        value_dim=4,
        d_model=16,
        decoder_hidden=16,
        n_time_features=4,
    )
    out = net(_x(), x_time=torch.randn(BATCH, LOOKBACK, 4))
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    with pytest.raises(ValueError, match="x_time is None"):
        net(_x())


def test_gru_rejects_shape_and_config_mismatch() -> None:
    """Wrong channel count, missing ids, and a mismatched prior width all fail."""
    with pytest.raises(ValueError, match="Expected 6 channels"):
        _gru()(torch.randn(BATCH, 3, LOOKBACK))
    with pytest.raises(ValueError, match="no concept_ids"):
        _gru(_conditioner())(_x())
    with pytest.raises(ValueError, match="must equal value_dim"):
        _gru(_conditioner(value_dim=99))


# ── the property that makes the comparison controlled ─────────────────────────
def test_aware_model_starts_identical_to_naive() -> None:
    """At initialisation the aware model is numerically the naive model.

    The zero-init gate means the two variants differ only in what they can *learn*,
    not in where they start, so a later difference cannot be an initialisation
    artifact.

    Compared by detaching the branch from one model rather than building two, so the
    weights are identical by construction and the comparison cannot be confounded by
    RNG consumption during initialisation.
    """
    aware = _gru(_conditioner())
    aware.eval()  # the decoder has dropout, which would differ between passes
    x, ids = _x(), _concept_ids()
    with torch.no_grad():
        with_branch = aware(x, concept_ids=ids)
        aware.conditioner = None  # the naive baseline is this model minus the branch
        without_branch = aware(x)
    torch.testing.assert_close(with_branch, without_branch)


def test_gate_opens_under_training() -> None:
    """alpha receives gradient, so the branch is genuinely learnable."""
    net = _gru(_conditioner())
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    # A zero gate zeroes alpha's own gradient path, so nudge it off zero first.
    with torch.no_grad():
        net.conditioner.alpha.fill_(0.1)

    loss = net(_x(), concept_ids=_concept_ids()).pow(2).mean()
    loss.backward()
    assert net.conditioner.alpha.grad is not None
    assert net.conditioner.alpha.grad.abs().item() > 0.0
    before = net.conditioner.alpha.item()
    opt.step()
    assert net.conditioner.alpha.item() != before


def test_lookup_table_stays_frozen() -> None:
    """The embedding table is an input, not a parameter: it must not receive gradient."""
    net = _gru(_conditioner(gate_init=1.0))
    net(_x(), concept_ids=_concept_ids()).pow(2).mean().backward()
    assert net.conditioner.lookup.embedding.weight.grad is None
    assert not net.conditioner.lookup.embedding.weight.requires_grad
    # The projection and gate, by contrast, must train.
    assert net.conditioner.project.weight.grad is not None


def test_unmapped_channel_gets_exactly_zero_prior() -> None:
    """A channel with no concept in any role receives no prior at all.

    Not merely a small one: the projection bias and LayerNorm shift would otherwise
    give every unmapped channel the same constant, acting as a spurious learned
    channel identity that the naive baseline does not have.
    """
    cond = _conditioner(gate_init=1.0)
    prior = cond(_concept_ids())
    assert torch.all(prior[-1] == 0.0), "unmapped channel leaked a non-zero prior"
    assert not torch.all(prior[0] == 0.0), "a mapped channel should get a real prior"


def test_partially_mapped_channel_still_gets_a_prior() -> None:
    """One resolved role is enough; only a fully unmapped channel is silenced."""
    cond = _conditioner(gate_init=1.0)
    half = torch.tensor([[0, -1]], dtype=torch.long)
    assert not torch.all(cond(half) == 0.0)


# ── metrics ───────────────────────────────────────────────────────────────────
def test_metrics_are_per_target() -> None:
    """Every target gets its own rmse/rrmse/r2, plus an aggregate mean."""
    preds, targets = torch.zeros(2, 3, 4), torch.ones(2, 3, 4)
    metrics = compute_all_metrics(preds, targets, ["tAir", "vpAir", "co2Air"], "val")
    assert metrics["val/rmse/tAir"] == pytest.approx(1.0)
    assert metrics["val/rmse/mean"] == pytest.approx(1.0)
    assert metrics["val/r2/tAir"] < 0.0  # constant-zero prediction is worse than the mean
    assert set(metrics) == {
        f"val/{m}/{t}" for m in ("rmse", "rrmse", "r2") for t in ("tAir", "vpAir", "co2Air")
    } | {"val/rmse/mean"}


def test_physical_rmse_matches_hand_calculation() -> None:
    """A normalized offset converts to the expected physical error.

    A +0.01 shift on tAir, whose domain is (-20, 40), must read as
    0.01 * 60 = 0.6 degC once denormalized.
    """
    names = ["tAir", "vpAir", "co2Air"]
    norm = ChannelNormalizer(names)
    targets = torch.full((2, 3, 4), 0.5)
    preds = targets + 0.01

    to_phys = lambda t: torch.from_numpy(  # noqa: E731
        norm.inverse_transform(t.permute(0, 2, 1).numpy(), channels=names)
    ).permute(0, 2, 1)
    rmse = rmse_per_target(to_phys(preds), to_phys(targets))

    assert rmse[0].item() == pytest.approx(0.6, abs=1e-3)  # tAir: 0.01 * (40 - -20)
    assert rmse[1].item() == pytest.approx(73.0, abs=1e-1)  # vpAir: 0.01 * 7300
    assert rmse[2].item() == pytest.approx(50.0, abs=1e-1)  # co2Air: 0.01 * 5000


def test_physical_rrmse_differs_from_normalised_rrmse() -> None:
    """RRMSE must be taken on denormalised values, and the two are not the same.

    At a normalised target of 0.5, tAir is 10 degC and the 0.6 degC error is 6 percent.
    The normalised pass divides the same error by 0.5 instead, giving 2 percent, which
    is a property of the channel bounds rather than of the forecast.
    """
    names = ["tAir", "vpAir", "co2Air"]
    norm = ChannelNormalizer(names)
    targets = torch.full((2, 3, 4), 0.5)
    preds = targets + 0.01

    to_phys = lambda t: torch.from_numpy(  # noqa: E731
        norm.inverse_transform(t.permute(0, 2, 1).numpy(), channels=names)
    ).permute(0, 2, 1)

    physical = rrmse_per_target(to_phys(preds), to_phys(targets))
    normalised = rrmse_per_target(preds, targets)

    assert physical[0].item() == pytest.approx(6.0, abs=1e-2)  # 0.6 degC of 10 degC
    assert normalised[0].item() == pytest.approx(2.0, abs=1e-2)  # 0.01 of 0.5
    assert physical[1].item() == pytest.approx(2.0, abs=1e-2)  # 73 Pa of 3650 Pa
    assert physical[2].item() == pytest.approx(2.0, abs=1e-2)  # 50 ppm of 2500 ppm


# ── LightningModule ───────────────────────────────────────────────────────────
class _StubDataModule:
    """Minimal stand-in exposing the metadata the module reads in setup()."""

    def __init__(self, has_concept_ids: bool = True, n_channels: int = N_CHANNELS) -> None:
        self.n_channels = n_channels
        self.target_indices = tuple(TARGETS)
        self.channel_names = tuple(f"ch{i}" for i in range(n_channels))
        self.has_concept_ids = has_concept_ids
        self.normalizer = None

    @property
    def concept_ids(self) -> torch.Tensor:
        """The per-channel ids, as the real datamodule exposes them."""
        return _concept_ids()


class _StubTrainer:
    """Just enough trainer for setup() to run without a real fit loop."""

    def __init__(self, datamodule: _StubDataModule) -> None:
        self.datamodule = datamodule


def _module(net: torch.nn.Module) -> ForecastingModule:
    """A module wrapping ``net`` with a dummy optimizer partial."""
    return ForecastingModule(net=net, optimizer=lambda params: torch.optim.SGD(params, lr=0.1))


def test_module_step_and_loss() -> None:
    """model_step returns a scalar loss and correctly shaped predictions."""
    module = _module(_gru())
    batch = {"x": _x(), "y": torch.randn(BATCH, len(TARGETS), HORIZON)}
    loss, preds, targets = module.model_step(batch)
    assert loss.ndim == 0
    assert preds.shape == targets.shape == (BATCH, len(TARGETS), HORIZON)


def test_setup_adopts_concept_ids_and_names() -> None:
    """setup() pulls the ids and the target names off the datamodule."""
    module = _module(_gru(_conditioner()))
    module.trainer = _StubTrainer(_StubDataModule())
    module.setup("fit")
    torch.testing.assert_close(module.concept_ids, _concept_ids())
    assert module.target_names == ["ch0", "ch2", "ch4"]


def test_setup_rejects_aware_model_without_concept_ids() -> None:
    """An aware model on a datamodule with no mapping would train on a zero prior."""
    module = _module(_gru(_conditioner()))
    module.trainer = _StubTrainer(_StubDataModule(has_concept_ids=False))
    with pytest.raises(ValueError, match="ontology-aware but the DataModule resolved no"):
        module.setup("fit")


def test_setup_rejects_channel_mismatch() -> None:
    """A model built for a different channel count fails with the fix to apply."""
    module = _module(_gru())
    module.trainer = _StubTrainer(_StubDataModule(n_channels=99))
    with pytest.raises(ValueError, match=r"Set model\.net\.num_channels=99"):
        module.setup("fit")


def test_naive_module_needs_no_concept_ids() -> None:
    """The baseline runs against a datamodule that resolved no mapping."""
    module = _module(_gru())
    module.trainer = _StubTrainer(_StubDataModule(has_concept_ids=False))
    module.setup("fit")
    assert module.concept_ids.numel() == 0
    out = module.forward({"x": _x()})
    assert out.shape == (BATCH, len(TARGETS), HORIZON)


# ── the yield geometry: a degenerate horizon ──────────────────────────────────
def _x_time() -> torch.Tensor:
    """Deterministic ``(B, L, F)`` calendar features, as the yield task enables them."""
    torch.manual_seed(321)
    return torch.randn(BATCH, LOOKBACK, 4)


@pytest.mark.parametrize("aware", [False, True])
def test_gru_emits_a_single_value_per_target(aware: bool) -> None:
    """With horizon=1 the GRU still honours the (B, M, H) contract.

    The yield task aggregates its horizon in the dataset, so the backbone predicts one
    number per target while keeping the week-long lookback and the calendar features.
    Nothing about the model changes; only the output shape does.
    """
    net = GRUForecaster(
        num_channels=N_CHANNELS,
        target_indices=[0],
        horizon=1,
        value_dim=4,
        d_model=16,
        n_time_features=4,
        decoder_hidden=16,
        conditioner=_conditioner(value_dim=4) if aware else None,
    )
    out = net(_x(), x_time=_x_time(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, 1, 1)


@pytest.mark.parametrize("aware", [False, True])
def test_linear_emits_a_single_value_per_target(aware: bool) -> None:
    """Same contract for the linear floor, which accepts and ignores the time features."""
    net = LinearForecaster(
        num_channels=N_CHANNELS,
        target_indices=[0],
        lookback=LOOKBACK,
        horizon=1,
        n_time_features=4,
        conditioner=_linear_gain_conditioner() if aware else None,
    )
    out = net(_x(), x_time=_x_time(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, 1, 1)


def test_yield_geometry_starts_identical_to_naive() -> None:
    """The zero gate still makes the aware yield model start as the naive one.

    Same property as test_aware_model_starts_identical_to_naive, re-checked at the yield
    geometry (horizon 1, calendar features on) so the controlled comparison is known to
    hold for this task too. Compared by detaching the branch rather than building two
    models, so RNG consumption during initialisation cannot confound it.
    """
    aware = GRUForecaster(
        num_channels=N_CHANNELS,
        target_indices=[0],
        horizon=1,
        value_dim=4,
        d_model=16,
        n_time_features=4,
        decoder_hidden=16,
        conditioner=_conditioner(value_dim=4, gate_init=0.0),
    )
    aware.eval()  # the decoder has dropout, which would differ between passes
    x, x_time, ids = _x(), _x_time(), _concept_ids()
    with torch.no_grad():
        with_branch = aware(x, x_time=x_time, concept_ids=ids)
        aware.conditioner = None
        without_branch = aware(x, x_time=x_time)
    torch.testing.assert_close(with_branch, without_branch)


# ── configs ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "name",
    [
        "gru_forecaster",
        "linear_forecaster",
        "dlinear_forecaster",
        "gru_yield",
        "linear_yield",
    ],
)
def test_model_config_composes(name: str) -> None:
    """Each model config composes and instantiates."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml", return_hydra_config=True, overrides=[f"model={name}"]
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.model._target_ == "src.models.forecasting_module.ForecastingModule"
        module = hydra.utils.instantiate(cfg.model)
        assert isinstance(module, ForecastingModule)
        assert module.net.is_ontology_aware is False
    GlobalHydra.instance().clear()


@pytest.mark.parametrize(
    "stem",
    [
        "gru_forecaster",
        "linear_forecaster",
        "dlinear_forecaster",
        "itransformer_forecaster",
        "gru_yield",
        "linear_yield",
    ],
)
def test_cgo_config_is_the_naive_config_plus_a_conditioner(stem: str) -> None:
    """The aware config differs from the naive one only in net.conditioner."""
    with initialize(version_base="1.3", config_path="../configs"):
        naive = compose(config_name="train.yaml", overrides=[f"model={stem}"]).model
        aware = compose(config_name="train.yaml", overrides=[f"model={stem}_cgo"]).model
        assert naive.net.conditioner is None
        assert aware.net.conditioner is not None
        assert aware.net.conditioner.gate_init == 0.0
        # Every other net field must be identical, or the comparison is confounded.
        differing = {k for k in naive.net if k != "conditioner" and naive.net[k] != aware.net[k]}
        assert not differing, f"aware config diverges beyond the conditioner: {differing}"
    GlobalHydra.instance().clear()


# ── experiments ───────────────────────────────────────────────────────────────
EXPERIMENTS = [
    "ams_linear_naive",
    "ams_linear_cgo",
    "ams_gru_naive",
    "ams_gru_cgo",
    "ams_dlinear_naive",
    "ams_dlinear_cgo",
    "ams_itransformer_naive",
    "ams_itransformer_cgo",
    "ams_patchtst_naive",
    "ams_patchtst_cgo",
    "ams_patchtst_ctrl",
    "ams_crossformer_naive",
    "ams_crossformer_cgo",
    "ams_timexer_naive",
    "ams_timexer_cgo",
    "ams_transformer_naive",
    "ams_transformer_cgo",
    "ams_tcn_naive",
    "ams_tcn_cgo",
    "linear_yield_naive",
    "linear_yield_cgo",
    "gru_yield_naive",
    "gru_yield_cgo",
]


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_config_composes(name: str) -> None:
    """Each short experiment resolves, including its window interpolations."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml", return_hydra_config=True, overrides=[f"experiment={name}"]
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        assert cfg.seed == 42
        assert cfg.trainer.max_epochs == 10
        assert len(cfg.data.csv_paths) == 1, "the short runs use one location"
        # Without a target, Hydra passes net through as a plain dict and training
        # fails at the optimizer with "empty parameter list".
        assert cfg.model.net.get("_target_"), "model.net has no _target_"
        # The interpolations must resolve, or the model and data would disagree on
        # the window and setup() would only catch it at run time.
        if "yield" in name:
            # data.horizon is the span YieldDataset aggregates; the model emits one
            # number, so the two are deliberately decoupled here.
            assert cfg.model.net.horizon == 1
            assert cfg.data.horizon > 1
        else:
            assert cfg.model.net.horizon == cfg.data.horizon
        if "gru" not in name and "tcn" not in name:
            assert cfg.model.net.lookback == cfg.data.lookback
        # The backbone's time-feature width must match what the datamodule emits, or the
        # GRU would either concatenate nothing or reject the batch at run time.
        expected_tf = N_TIME_FEATURES if cfg.data.with_time_features else 0
        assert cfg.model.net.n_time_features == expected_tf
    GlobalHydra.instance().clear()


@pytest.mark.parametrize(
    "stem",
    [
        "ams_linear",
        "ams_gru",
        "ams_dlinear",
        "ams_itransformer",
        "ams_patchtst",
        "ams_crossformer",
        "linear_yield",
        "gru_yield",
    ],
)
def test_experiment_pair_differs_only_in_the_model(stem: str) -> None:
    """The naive and aware runs of a pair must be identical everywhere else.

    Data, split, seed and epoch budget all have to match, or a difference in results
    could be attributed to the ontology when it came from the setup.
    """
    with initialize(version_base="1.3", config_path="../configs"):
        naive = compose(config_name="train.yaml", overrides=[f"experiment={stem}_naive"])
        aware = compose(config_name="train.yaml", overrides=[f"experiment={stem}_cgo"])

        # Compared unresolved: some values interpolate through the Hydra runtime, which
        # only exists during a real run. What matters here is that the two configs are
        # written identically, and test_experiment_config_composes resolves separately.
        for section in ("data", "trainer", "callbacks"):
            assert OmegaConf.to_container(naive[section]) == OmegaConf.to_container(
                aware[section]
            ), f"{stem}: the pair diverges in {section}"
        assert naive.seed == aware.seed

        assert naive.model.net.conditioner is None
        assert aware.model.net.conditioner is not None
        assert aware.model.net.conditioner.gate_init == 0.0
    GlobalHydra.instance().clear()


# ── TimeSeriesLibrary adapter ─────────────────────────────────────────────────
pytest.importorskip("einops", reason="needs: uv sync --extra tslib")
_TSLIB = pytest.mark.skipif(
    not (rootutils.find_root(indicator=".project-root") / "TimeSeriesLibrary" / "models").is_dir(),
    reason="needs: git submodule update --init --recursive",
)


def _dlinear(conditioner: OntologyConditioner | None = None, **kwargs) -> TSLibBackbone:
    """The submodule's DLinear behind the adapter, aware when a conditioner is given."""
    return TSLibBackbone(
        "DLinear",
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        lookback=LOOKBACK,
        horizon=HORIZON,
        conditioner=conditioner,
        moving_avg=5,
        **kwargs,
    )


def _dlinear_prior(**kwargs) -> OntologyConditioner:
    """A conditioner that fits DLinear's site: width horizon, LayerNorm'd."""
    return _conditioner(value_dim=HORIZON, **kwargs)


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
def test_tslib_shape_contract(aware: bool) -> None:
    """A wrapped model honours (B, N, L) -> (B, M, H) despite its own (B, L, N)."""
    net = _dlinear(_dlinear_prior() if aware else None)
    out = net(_x(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_tslib_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through the fork."""
    net = _dlinear(_dlinear_prior())
    net.eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_dlinear_prior_is_not_absorbable() -> None:
    """With shared weights DLinear has no per-channel bias, so the offset is real.

    Contrast ``test_gru_prior_is_absorbable_into_the_input_bias``. Non-absorbable is not
    the same as useful, though: DLinear is channel independent, so the prior can only be
    a per-channel forecast offset. See configs/model/dlinear_forecaster_cgo.yaml.
    """
    net = _dlinear(_dlinear_prior(gate_init=0.6))
    assert net.net.individual is False, "individual=True would make the offset absorbable"
    with torch.no_grad():
        aware_out = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        naive_out = net(_x())
    assert not torch.allclose(aware_out, naive_out, atol=1e-5)


@_TSLIB
def test_tslib_prior_is_added_inside_the_model_not_to_the_input() -> None:
    """The site is the forecast: the offset appears verbatim on the output.

    With alpha open and DLinear's shared weights, the aware output minus the naive one
    must equal the prior broadcast over the batch. If the prior had been added to the
    input instead, it would have passed through the trend/seasonal maps and this would
    not hold.
    """
    cond = _dlinear_prior(gate_init=1.0)
    net = _dlinear(cond).eval()
    ids = _concept_ids()
    with torch.no_grad():
        aware_out = net(_x(), concept_ids=ids)
        net.conditioner = None
        naive_out = net(_x())
        expected = cond(ids)[TARGETS].unsqueeze(0).expand(BATCH, -1, -1)
    torch.testing.assert_close(aware_out - naive_out, expected, atol=1e-5, rtol=1e-4)


@_TSLIB
def test_tslib_unlisted_model_is_refused() -> None:
    """Being in the registry is what makes a model allowed; a typo names the list."""
    with pytest.raises(ValueError, match="not an allowed Time-Series-Library model"):
        TSLibBackbone("Nope", N_CHANNELS, TARGETS, LOOKBACK, HORIZON)


@_TSLIB
def test_tslib_naive_only_model_refuses_a_conditioner() -> None:
    """A model with no registered site cannot be conditioned by accident."""
    with pytest.raises(ValueError, match="naive-only baseline"):
        TSLibBackbone(
            "TSMixer",
            N_CHANNELS,
            TARGETS,
            LOOKBACK,
            HORIZON,
            conditioner=_dlinear_prior(),
            d_model=16,
            e_layers=1,
        )


@_TSLIB
def test_tslib_refuses_wrong_prior_width() -> None:
    """The prior must match the site's width, and the error names the override."""
    with pytest.raises(ValueError, match="must equal pred_len"):
        _dlinear(_conditioner(value_dim=HORIZON + 1))


@_TSLIB
def test_tslib_refuses_unnormalised_prior() -> None:
    """No LayerNorm means no scale control, which is how the 13.5 RMS runaway happened."""
    with pytest.raises(ValueError, match="LayerNorm"):
        _dlinear(_conditioner(value_dim=HORIZON, layer_norm=False))


@_TSLIB
def test_tslib_registry_cannot_outrun_the_fork(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the registry claims a site the checked-out fork lacks, fail at construction.

    Otherwise an aware config would silently train a naive model.
    """
    from src.models.components import tslib_backbone

    class Stub(torch.nn.Module):
        def __init__(self, configs, **kwargs) -> None:
            super().__init__()

        def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):  # no prior=
            return x_enc

    monkeypatch.setitem(tslib_backbone.PRIOR_SITES, "Stub", "pred_len")
    monkeypatch.setattr(tslib_backbone, "load_tslib_model_class", lambda name: Stub)
    with pytest.raises(RuntimeError, match="does not accept prior="):
        TSLibBackbone("Stub", N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=_dlinear_prior())


@_TSLIB
def test_tslib_aware_requires_concept_ids() -> None:
    """Conditioning with no ids is a silent no-op, so it must fail instead."""
    net = _dlinear(_dlinear_prior())
    with pytest.raises(ValueError, match="no concept_ids"):
        net(_x())


D_MODEL = 16


def _itransformer(
    conditioner: OntologyConditioner | None = None,
    n_time_features: int = 0,
    output_conditioner: OntologyConditioner | None = None,
):
    """The submodule's iTransformer behind the adapter, tiny."""
    return TSLibBackbone(
        "iTransformer",
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        lookback=LOOKBACK,
        horizon=HORIZON,
        n_time_features=n_time_features,
        conditioner=conditioner,
        output_conditioner=output_conditioner,
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    )


def _itransformer_prior(**kwargs) -> OntologyConditioner:
    """A conditioner that fits iTransformer's site: width d_model, LayerNorm'd."""
    return _conditioner(value_dim=D_MODEL, **kwargs)


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
@pytest.mark.parametrize("n_time_features", [0, 4])
def test_itransformer_shape_contract(aware: bool, n_time_features: int) -> None:
    """Works with and without the extra time-feature tokens the embedding appends.

    With time features the token count is N + F while the prior is (N, d_model); the
    fork adds it to the first N tokens only, so the F must not break the broadcast.
    """
    net = _itransformer(_itransformer_prior() if aware else None, n_time_features)
    x_time = torch.randn(BATCH, LOOKBACK, n_time_features) if n_time_features else None
    out = net(_x(), x_time=x_time, concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_itransformer_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through the fork."""
    net = _itransformer(_itransformer_prior())
    net.eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_itransformer_prior_reaches_the_forecast() -> None:
    """With the gate open, the prior changes the output, and through attention.

    Unlike DLinear the change is not a verbatim offset: the prior shifts the variate
    tokens that cross-variate attention is computed on, so a shift on one channel can
    change another channel's forecast. That is the property that makes this backbone the
    real test of the ontology's relational content.
    """
    net = _itransformer(_itransformer_prior(gate_init=1.0)).eval()
    ids = _concept_ids()
    with torch.no_grad():
        aware_out = net(_x(), concept_ids=ids)
        net.conditioner = None
        naive_out = net(_x())
    assert not torch.allclose(aware_out, naive_out, atol=1e-5)


@_TSLIB
def test_itransformer_refuses_wrong_prior_width() -> None:
    """The prior must match d_model, and the error names the override."""
    with pytest.raises(ValueError, match="must equal d_model"):
        _itransformer(_conditioner(value_dim=D_MODEL + 1))


def _output_prior(**kwargs) -> OntologyConditioner:
    """An output conditioner that fits the forecast: width horizon, LayerNorm'd."""
    return _conditioner(value_dim=HORIZON, **kwargs)


def _output_term(net: TSLibBackbone, with_branch: torch.Tensor) -> torch.Tensor:
    """The forecast with the output branch minus the same forecast without it."""
    with torch.no_grad():
        branch = net.output_conditioner
        net.output_conditioner = None
        without = net(_x(), concept_ids=_concept_ids())
        net.output_conditioner = branch
    return with_branch - without


@_TSLIB
@pytest.mark.parametrize("with_input", [False, True])
def test_output_prior_starts_identical(with_input: bool) -> None:
    """At gate 0 the output branch changes nothing, with or without the input branch."""
    net = _itransformer(
        _itransformer_prior() if with_input else None, output_conditioner=_output_prior()
    ).eval()
    with torch.no_grad():
        out = net(_x(), concept_ids=_concept_ids())
    torch.testing.assert_close(_output_term(net, out), torch.zeros_like(out))


@_TSLIB
@pytest.mark.parametrize("input_shuffle", [None, 1])
def test_output_prior_adds_each_channels_own_prior(input_shuffle: int | None) -> None:
    """The output branch adds the channel's own prior to its forecast, verbatim.

    It holds when the input branch is the shuffled control: the shuffle never reaches the
    output, so every target's forecast still moves by its own prior.
    """
    net = _itransformer(
        _itransformer_prior(gate_init=1.0, shuffle_seed=input_shuffle),
        output_conditioner=_output_prior(gate_init=1.0),
    ).eval()
    with torch.no_grad():
        out = net(_x(), concept_ids=_concept_ids())
        own = net.output_conditioner(_concept_ids())[TARGETS]  # (M, H)
    term = _output_term(net, out)
    torch.testing.assert_close(term, own.expand_as(term))
    assert own.abs().sum() > 0


@_TSLIB
def test_output_only_model_is_aware_and_needs_ids() -> None:
    """An output branch alone makes the model ontology-aware, so it needs concept ids."""
    net = _itransformer(output_conditioner=_output_prior())
    assert net.conditioner is None
    assert net.is_ontology_aware
    with pytest.raises(ValueError, match="no concept_ids"):
        net(_x())


@_TSLIB
def test_output_prior_refuses_a_shuffled_control() -> None:
    """The output branch always takes the channel's own prior."""
    with pytest.raises(ValueError, match="shuffle_seed must be null"):
        _itransformer(output_conditioner=_output_prior(shuffle_seed=1))


@_TSLIB
def test_output_prior_refuses_wrong_width() -> None:
    """The output prior must span the horizon, and the error names the override."""
    with pytest.raises(ValueError, match="must equal pred_len"):
        _itransformer(output_conditioner=_conditioner(value_dim=HORIZON + 1))


def test_imputer_refuses_an_output_prior() -> None:
    """Imputation has no forecast to add an output prior to."""
    with pytest.raises(ValueError, match="no forecast to add an output prior"):
        TSLibImputer(
            "iTransformer",
            num_channels=N_CHANNELS,
            lookback=LOOKBACK,
            horizon=1,
            output_conditioner=_output_prior(),
        )


def _patchtst(conditioner: torch.nn.Module | None = None) -> TSLibBackbone:
    """The submodule's PatchTST behind the adapter, tiny."""
    return TSLibBackbone(
        "PatchTST",
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        lookback=LOOKBACK,
        horizon=HORIZON,
        conditioner=conditioner,
        model_kwargs={"patch_len": 4, "stride": 2},
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    )


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
def test_patchtst_shape_contract(aware: bool) -> None:
    """(B, N, L) -> (B, M, H) with and without the prior on the patch tokens."""
    net = _patchtst(_itransformer_prior() if aware else None)  # same width: d_model
    out = net(_x(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_patchtst_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through the fork."""
    net = _patchtst(_itransformer_prior())
    net.eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_patchtst_prior_is_the_only_source_of_channel_identity() -> None:
    """Naive PatchTST is permutation-equivariant over channels; the prior breaks that.

    With shared weights and the channel axis folded into the batch, permuting the
    input channels permutes the output identically. That is the precise sense in which
    the naive model has no channel identity, and the property the prior must break.
    """
    torch.manual_seed(0)
    x = torch.randn(BATCH, N_CHANNELS, LOOKBACK)
    perm = torch.tensor([1, 0, 3, 2, 5, 4])
    all_targets = list(range(N_CHANNELS))

    naive = TSLibBackbone(
        "PatchTST",
        N_CHANNELS,
        all_targets,
        LOOKBACK,
        HORIZON,
        model_kwargs={"patch_len": 4, "stride": 2},
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        torch.testing.assert_close(naive(x[:, perm]), naive(x)[:, perm])

    aware = TSLibBackbone(
        "PatchTST",
        N_CHANNELS,
        all_targets,
        LOOKBACK,
        HORIZON,
        conditioner=_itransformer_prior(gate_init=1.0),
        model_kwargs={"patch_len": 4, "stride": 2},
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    ).eval()
    ids = _concept_ids()
    with torch.no_grad():
        assert not torch.allclose(
            aware(x[:, perm], concept_ids=ids), aware(x, concept_ids=ids)[:, perm]
        )


def _crossformer(
    conditioner: torch.nn.Module | None = None, target_indices: list[int] | None = None
) -> TSLibBackbone:
    """The submodule's Crossformer behind the adapter, tiny."""
    return TSLibBackbone(
        "Crossformer",
        num_channels=N_CHANNELS,
        target_indices=TARGETS if target_indices is None else target_indices,
        lookback=48,  # seg_len is hard-coded to 12 upstream; 48 gives 4 segments
        horizon=HORIZON,
        conditioner=conditioner,
        d_model=D_MODEL,
        n_heads=2,
        e_layers=2,
        d_ff=32,
        factor=1,
        dropout=0.0,
    )


def _x48() -> torch.Tensor:
    """A deterministic 48-step window for Crossformer's segment length."""
    torch.manual_seed(0)
    return torch.randn(BATCH, N_CHANNELS, 48)


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
def test_crossformer_shape_contract(aware: bool) -> None:
    """(B, N, L) -> (B, M, H); Crossformer pads the horizon to a multiple of seg_len."""
    net = _crossformer(_itransformer_prior() if aware else None)  # same width: d_model
    out = net(_x48(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_crossformer_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through the fork."""
    net = _crossformer(_itransformer_prior())
    net.eval()
    with torch.no_grad():
        with_branch = net(_x48(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x48())
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_crossformer_token_prior_is_absorbable_into_enc_pos_embedding() -> None:
    """Why the Crossformer pair must be read like the GRU's, not like PatchTST's.

    Crossformer owns a free per-variate embedding of shape (1, N, seg, d_model). The
    prior added at the token site is exactly a shift of that parameter, so the naive
    model reproduces the aware one. Any measured gap is an optimisation effect. Naive
    Crossformer is already the free-identity variant; compare it with patchtst_ctrl.
    """
    cond = _itransformer_prior(gate_init=1.0)
    net = _crossformer(cond, target_indices=list(range(N_CHANNELS))).eval()
    x, ids = _x48(), _concept_ids()
    with torch.no_grad():
        aware_out = net(x, concept_ids=ids)
        net.conditioner = None
        naive_out = net(x)
        net.net.enc_pos_embedding += cond(ids)[None, :, None, :]
        folded_out = net(x)
    assert not torch.allclose(aware_out, naive_out, atol=1e-5), "the prior must matter"
    torch.testing.assert_close(aware_out, folded_out, atol=1e-5, rtol=1e-4)


def _timexer(
    conditioner: torch.nn.Module | None = None, n_time_features: int = 0
) -> TSLibBackbone:
    """The submodule's TimeXer behind the adapter, tiny, upstream's features=M layout."""
    return TSLibBackbone(
        "TimeXer",
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        lookback=LOOKBACK,
        horizon=HORIZON,
        n_time_features=n_time_features,
        conditioner=conditioner,
        features="M",
        use_norm=1,
        patch_len=4,  # LOOKBACK=12 -> 3 patches
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    )


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
@pytest.mark.parametrize("n_time_features", [0, 4])
def test_timexer_shape_contract(aware: bool, n_time_features: int) -> None:
    """(B, N, L) -> (B, M, H) with and without the extra time-feature tokens."""
    net = _timexer(_itransformer_prior() if aware else None, n_time_features)
    x_time = torch.randn(BATCH, LOOKBACK, n_time_features) if n_time_features else None
    out = net(_x(), x_time=x_time, concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_timexer_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through the fork."""
    net = _timexer(_itransformer_prior())
    net.eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_timexer_exogenous_prior_reaches_the_targets() -> None:
    """A prior on non-target channels alone changes the targets' forecast.

    The prior enters the variate tokens every channel cross-attends to, so it can
    change what a target reads from another channel, not only how a channel processes
    itself.
    """
    cond = _itransformer_prior(gate_init=1.0)
    net = _timexer(cond).eval()
    ids = _concept_ids()
    exo_only = ids.clone()
    exo_only[TARGETS] = -1  # endogenous rows unmapped -> zero prior on the targets' own tokens
    with torch.no_grad():
        with_exo_prior = net(_x(), concept_ids=exo_only)
        net.conditioner = None
        naive_out = net(_x())
    assert not torch.allclose(with_exo_prior, naive_out, atol=1e-5)


def _transformer(conditioner: torch.nn.Module | None = None) -> TSLibBackbone:
    """The submodule's vanilla Transformer behind the adapter, tiny, with a decoder prefix."""
    return TSLibBackbone(
        "Transformer",
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        lookback=LOOKBACK,
        horizon=HORIZON,
        label_len=LOOKBACK // 2,
        n_time_features=4,
        conditioner=conditioner,
        d_model=D_MODEL,
        n_heads=2,
        e_layers=1,
        d_layers=1,
        d_ff=32,
        factor=1,
        dropout=0.0,
    )


def _transformer_prior(**kwargs) -> OntologyConditioner:
    """A conditioner that fits DataEmbedding's prior: width d_model, LayerNorm'd."""
    return _conditioner(value_dim=D_MODEL, **kwargs)


def _transformer_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic window plus encoder and decoder time features."""
    torch.manual_seed(7)
    return (
        torch.randn(BATCH, N_CHANNELS, LOOKBACK),
        torch.randn(BATCH, LOOKBACK, 4),
        torch.randn(BATCH, HORIZON, 4),
    )


@_TSLIB
@pytest.mark.parametrize("aware", [False, True])
def test_transformer_shape_contract_with_decoder_prefix(aware: bool) -> None:
    """Encoder-decoder path: the adapter's label_len prefix and x_mark_dec line up."""
    net = _transformer(_transformer_prior() if aware else None)
    x, xt, yt = _transformer_inputs()
    out = net(x, x_time=xt, y_time=yt, concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware


@_TSLIB
def test_transformer_cgo_starts_identical_to_naive() -> None:
    """The zero-gate property survives the trip through DataEmbedding."""
    net = _transformer(_transformer_prior()).eval()
    x, xt, yt = _transformer_inputs()
    with torch.no_grad():
        with_branch = net(x, x_time=xt, y_time=yt, concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(x, x_time=xt, y_time=yt)
    torch.testing.assert_close(with_branch, without_branch)


@_TSLIB
def test_transformer_embedding_prior_reaches_the_forecast() -> None:
    """With the gate open the prior, added inside DataEmbedding, changes the output."""
    net = _transformer(_transformer_prior(gate_init=1.0)).eval()
    x, xt, yt = _transformer_inputs()
    with torch.no_grad():
        aware_out = net(x, x_time=xt, y_time=yt, concept_ids=_concept_ids())
        net.conditioner = None
        naive_out = net(x, x_time=xt, y_time=yt)
    assert not torch.allclose(aware_out, naive_out, atol=1e-5)


@_TSLIB
def test_transformer_refuses_wrong_prior_width() -> None:
    """The prior must match d_model."""
    with pytest.raises(ValueError, match="must equal d_model"):
        _transformer(_conditioner(value_dim=D_MODEL + 1))


# ── TCN ───────────────────────────────────────────────────────────────────────
def _tcn(conditioner: OntologyConditioner | None = None, value_dim: int = 4) -> TCNForecaster:
    """A small TCN forecaster, ontology-aware when a conditioner is given."""
    return TCNForecaster(
        num_channels=N_CHANNELS,
        target_indices=TARGETS,
        horizon=HORIZON,
        value_dim=value_dim,
        d_model=16,
        num_layers=2,
        kernel_size=3,
        dropout=0.0,
        decoder_hidden=16,
        n_time_features=0,
        conditioner=conditioner,
    )


@pytest.mark.parametrize("aware", [False, True])
def test_tcn_shape_contract(aware: bool) -> None:
    """(B, N, L) -> (B, M, H) for both variants."""
    net = _tcn(_conditioner() if aware else None)
    out = net(_x(), concept_ids=_concept_ids() if aware else None)
    assert out.shape == (BATCH, len(TARGETS), HORIZON)
    assert net.is_ontology_aware is aware
    assert net.receptive_field == 1 + 2 * 2 * (2**2 - 1)  # 13 steps, covers LOOKBACK=12


def test_tcn_cgo_starts_identical_to_naive() -> None:
    """A zero gate makes the aware model the naive one at step 0."""
    net = _tcn(_conditioner()).eval()
    with torch.no_grad():
        with_branch = net(_x(), concept_ids=_concept_ids())
        net.conditioner = None
        without_branch = net(_x())
    torch.testing.assert_close(with_branch, without_branch)


def test_tcn_is_causal() -> None:
    """Changing the last input step cannot change any earlier encoder output."""
    net = _tcn().eval()
    x = _x()
    x2 = x.clone()
    x2[:, :, -1] += 5.0
    with torch.no_grad():
        tokens = lambda inp: net.value_embed(inp.unsqueeze(-1)).permute(0, 2, 1, 3)  # noqa: E731
        h1 = net.encoder(tokens(x).reshape(BATCH, LOOKBACK, -1).transpose(1, 2))
        h2 = net.encoder(tokens(x2).reshape(BATCH, LOOKBACK, -1).transpose(1, 2))
    torch.testing.assert_close(h1[:, :, :-1], h2[:, :, :-1])
    assert not torch.allclose(h1[:, :, -1], h2[:, :, -1])


def test_tcn_rejects_mismatched_prior_width() -> None:
    """The prior must match value_dim, as in the GRU."""
    with pytest.raises(ValueError, match="must equal value_dim"):
        _tcn(_conditioner(value_dim=5))


# ── identity control ──────────────────────────────────────────────────────────
def test_learned_channel_prior_matches_the_conditioner_contract() -> None:
    """Drop-in for OntologyConditioner: same shape, same gate, same masking."""
    ctrl = LearnedChannelPrior(N_CHANNELS, out_dim=D_MODEL)
    prior = ctrl(_concept_ids())
    assert prior.shape == (N_CHANNELS, D_MODEL)
    assert torch.all(prior == 0.0), "zero gate must give a zero prior"
    assert isinstance(ctrl.norm, torch.nn.LayerNorm)
    assert ctrl.out_dim == D_MODEL

    ctrl = LearnedChannelPrior(N_CHANNELS, out_dim=D_MODEL, gate_init=1.0)
    prior = ctrl(_concept_ids())
    assert torch.all(prior[-1] == 0.0), "unmapped channels must be masked like the CGO prior"
    assert not torch.all(prior[0] == 0.0)


def test_learned_channel_prior_ignores_concept_content() -> None:
    """The control must not see the ontology: only the row count and the -1 mask."""
    ctrl = LearnedChannelPrior(N_CHANNELS, out_dim=D_MODEL, gate_init=1.0)
    ids = _concept_ids()
    shuffled = ids.clone()
    shuffled[:-1] = ids[:-1].flip(0)  # different concepts, same mask
    torch.testing.assert_close(ctrl(ids), ctrl(shuffled))


def test_learned_channel_prior_rejects_channel_count_mismatch() -> None:
    """A control sized for a different channel set is a configuration error."""
    with pytest.raises(ValueError, match="rows"):
        LearnedChannelPrior(N_CHANNELS + 1, out_dim=D_MODEL)(_concept_ids())


@_TSLIB
def test_patchtst_ctrl_is_accepted_by_the_adapter() -> None:
    """The adapter's site checks pass for the control exactly as for the CGO prior."""
    net = _patchtst(LearnedChannelPrior(N_CHANNELS, out_dim=D_MODEL))
    assert net.is_ontology_aware
    assert net(_x(), concept_ids=_concept_ids()).shape == (BATCH, len(TARGETS), HORIZON)


def test_freq_code_matches_our_time_feature_count() -> None:
    """freq sizes their time embedding, so it must follow n_time_features.

    Reading it as a sampling rate is the trap: 5-minute data looks like ``t``, but
    ``t`` means five features while the data layer emits four.
    """
    assert freq_code_for(4) == "h"
    assert freq_code_for(5) == "t"
    with pytest.raises(ValueError, match="No Time-Series-Library freq code"):
        freq_code_for(7)


def test_gru_prior_is_absorbable_into_the_input_bias() -> None:
    """The GRU prior adds no expressivity, and this pins that finding down.

    The prior is constant in batch and time, and the GRU's first operation is affine,
    so ``W_ih(S + P) + b_ih == W_ih S + (W_ih P + b_ih)``. The naive model reproduces
    the aware one exactly by shifting a free bias. Any measured difference between the
    two is therefore an optimisation effect, never an information effect.

    Guards against reintroducing the claim that the GRU escapes this because the prior
    enters "before a nonlinearity": the nonlinearity comes after the affine map.
    """
    cond = _conditioner(gate_init=2.5)  # emphatically non-zero
    net = _gru(cond).eval()
    x, ids = _x(), _concept_ids()
    with torch.no_grad():
        aware_out = net(x, concept_ids=ids)
        prior_flat = cond(ids).reshape(-1)  # (N*d_v,) in flatten order
        net.encoder.bias_ih_l0 += net.encoder.weight_ih_l0 @ prior_flat
        net.conditioner = None
        folded_out = net(x)
    assert prior_flat.abs().max() > 1.0, "the prior must be large enough to matter"
    torch.testing.assert_close(aware_out, folded_out, atol=1e-6, rtol=1e-5)


def test_gain_is_positive_for_any_gate() -> None:
    """The gain must never flip the input's sign, whatever the gate learns.

    An additive ``1 + alpha * prior`` gain goes negative once ``alpha * prior < -1``,
    which inverts the input and diverges. DLinear hit this: the gate reached -0.83 and
    validation RMSE went from 0.68 to 13 degC. Log-space parameterisation makes the
    failure unreachable.
    """
    cond = _linear_gain_conditioner(gate_init=-5.0)  # far past the additive breakdown
    with torch.no_grad():
        gain = torch.exp(cond(_concept_ids()))
    assert torch.all(gain > 0.0), "a gain must stay positive"
    assert gain[-1].item() == pytest.approx(1.0), "unmapped channels stay untouched"

    net = LinearForecaster(N_CHANNELS, TARGETS, LOOKBACK, HORIZON, conditioner=cond)
    assert torch.isfinite(net(_x(), concept_ids=_concept_ids())).all()


# ── shuffled control and init pairing ─────────────────────────────────────────
def test_shuffled_prior_is_a_permutation_of_the_cgo_prior() -> None:
    """Same vectors, other channels: the rows are a permutation among mapped channels."""
    ids = _concept_ids()
    cgo = _conditioner(gate_init=1.0)
    shuf = _conditioner(gate_init=1.0, shuffle_seed=11)
    shuf.load_state_dict(cgo.state_dict())
    a, b = cgo(ids).detach(), shuf(ids).detach()
    assert not torch.allclose(a, b)
    # The unmapped channel keeps its exactly-zero prior.
    assert torch.allclose(b[-1], torch.zeros(b.shape[1]))
    # Every row of the shuffled prior is some row of the CGO prior (mapped channels only).
    mapped = (ids >= 0).any(dim=-1)
    for row in b[mapped]:
        assert any(torch.allclose(row, r, atol=1e-6) for r in a[mapped])
    # ... and it is a bijection.
    sa = a[mapped].sum(dim=0)
    sb = b[mapped].sum(dim=0)
    torch.testing.assert_close(sa, sb)


def test_shuffled_prior_is_deterministic_per_seed() -> None:
    """The permutation is fixed by the seed, so a run is reproducible and seeds differ."""
    ids = _concept_ids()
    base = _conditioner(gate_init=1.0)
    outs = []
    for seed in (1, 1, 2):
        c = _conditioner(gate_init=1.0, shuffle_seed=seed)
        c.load_state_dict(base.state_dict())
        outs.append(c(ids).detach())
    torch.testing.assert_close(outs[0], outs[1])
    assert not torch.allclose(outs[0], outs[2])


def test_shuffled_prior_starts_identical_to_naive() -> None:
    """Gate at zero: the shuffled arm begins exactly where the naive model does."""
    net = _gru(_conditioner(shuffle_seed=4))
    net.eval()
    x, ids = _x(), _concept_ids()
    with torch.no_grad():
        with_branch = net(x, concept_ids=ids)
        net.conditioner = None
        without = net(x)
    torch.testing.assert_close(with_branch, without)


def test_conditioner_init_does_not_disturb_the_global_rng() -> None:
    """Building a conditioner (or the learned prior) leaves the backbone init paired.

    Hydra builds the conditioner before the backbone. If the branch consumed global
    RNG, naive and aware backbones would start from different weights at the same seed.
    """
    table = _lookup()  # built up front: the real table is loaded from disk, no RNG involved
    torch.manual_seed(0)
    naive = _gru(None)
    torch.manual_seed(0)
    aware = _gru(OntologyConditioner(lookup=table, out_dim=4))
    torch.manual_seed(0)
    ctrl = _gru(LearnedChannelPrior(N_CHANNELS, 4))
    for a, b in ((naive, aware), (naive, ctrl)):
        torch.testing.assert_close(a.encoder.weight_ih_l0, b.encoder.weight_ih_l0)


def test_conditioner_params_are_the_same_across_builds() -> None:
    """The branch's own init is fixed, whatever the global seed was."""
    torch.manual_seed(1)
    a = _conditioner()
    torch.manual_seed(2)
    b = _conditioner()
    torch.testing.assert_close(a.project.weight, b.project.weight)


# ── TSLib yield regressor ─────────────────────────────────────────────────────
_TSLIB = pytest.mark.skipif(
    not (rootutils.find_root(indicator=".project-root") / "TimeSeriesLibrary" / "models").is_dir(),
    reason="TimeSeriesLibrary submodule not checked out",
)


def _yield_regressor(
    model_name: str, conditioner=None, readout_horizon: int = 4, **extra
) -> TSLibYieldRegressor:
    kw = {
        "d_model": 8,
        "n_heads": 2,
        "e_layers": 1,
        "d_ff": 16,
        "factor": 1,
        "dropout": 0.0,
        "activation": "gelu",
    }
    if model_name == "DLinear":
        kw = {"model_kwargs": {"individual": False}, "moving_avg": 5}
    if model_name == "Transformer":
        kw["d_layers"] = 1
        kw["label_len"] = LOOKBACK // 2
    return TSLibYieldRegressor(
        model_name,
        num_channels=N_CHANNELS,
        target_indices=[N_CHANNELS],  # a target-only channel past the inputs
        lookback=LOOKBACK,
        horizon=1,
        readout_horizon=readout_horizon,
        n_time_features=N_TIME_FEATURES,
        conditioner=conditioner,
        **kw,
        **extra,
    )


@_TSLIB
@pytest.mark.parametrize("model_name", ["DLinear", "iTransformer", "PatchTST", "Transformer"])
def test_tslib_yield_regressor_emits_one_value_per_target(model_name: str) -> None:
    """(B, N, L) -> (B, M, 1) with the target index past the inputs, naive and aware."""
    out_dim = 4 if model_name == "DLinear" else 8
    for cond in (None, _conditioner(value_dim=out_dim)):
        net = _yield_regressor(model_name, cond)
        x_time = torch.randn(BATCH, LOOKBACK, N_TIME_FEATURES)
        y_time = torch.randn(BATCH, 24, N_TIME_FEATURES)  # the week's marks, wider than pred_len
        out = net(_x(), x_time, y_time, concept_ids=_concept_ids() if cond else None)
        assert out.shape == (BATCH, 1, 1)
        assert net.target_indices == [N_CHANNELS]
        assert net.horizon == 1


@_TSLIB
def test_tslib_yield_regressor_rejects_a_scalar_readout_horizon() -> None:
    """readout_horizon < 2 would leave DLinear's prior site un-normalisable."""
    with pytest.raises(ValueError, match="readout_horizon"):
        _yield_regressor("DLinear", readout_horizon=1)


# ── epoch-end metrics: pooled R2, persistence, skill, the test-window dump ───
class _Recorder:
    """Collects what the module logs at epoch end."""

    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def __call__(self, name: str, value, **_) -> None:
        self.values[name] = float(value)


def _yield_module_for_metrics(tmp_path: Path) -> tuple[ForecastingModule, _Recorder]:
    from src.data.components.normalization import ChannelNormalizer

    module = _module(_gru())
    module.target_names = ["mcFruitHar"]
    module._normalizer = ChannelNormalizer(["mcFruitHar"])
    module.task = "yield"
    module._persistence_idx = [0]
    module.trainer = type("T", (), {"default_root_dir": str(tmp_path)})()
    rec = _Recorder()
    module.log = rec
    return module, rec


def test_epoch_end_logs_pooled_r2_persistence_and_skill(tmp_path: Path) -> None:
    """R2 is over the pooled split (not a per-batch mean); skill compares with last week's mean."""
    module, rec = _yield_module_for_metrics(tmp_path)
    torch.manual_seed(0)
    # two batches whose targets barely vary inside a batch but do vary across batches
    truth = [torch.full((4, 1, 1), 0.60), torch.full((4, 1, 1), 0.80)]
    preds = [t + 0.02 for t in truth]  # a small, constant error
    persist = [t + 0.10 for t in truth]  # persistence is five times worse
    for t, p, q in zip(truth, preds, persist, strict=True):
        module._epoch_cache.setdefault("test", []).append(
            {
                "preds": p,
                "targets": t,
                "persistence": q,
                "series": torch.zeros(4, dtype=torch.long),
                "start": torch.arange(4),
            }
        )
    module._log_physical_metrics("test")
    v = rec.values
    # pooled R2: constant error 0.02 on targets with sd 0.1 (normalised) -> 1 - 0.0004/0.01
    assert v["test/phys/r2_mcFruitHar"] == pytest.approx(0.96, abs=1e-3)
    assert v["test/phys/rrmse_persistence_mcFruitHar"] > v["test/phys/rrmse_mcFruitHar"]
    assert v["test/phys/skill_mcFruitHar"] == pytest.approx(1 - 0.02 / 0.10, abs=1e-3)
    dump = pd.read_csv(tmp_path / "test_windows.csv")
    assert len(dump) == 8
    assert list(dump.columns) == [
        "series",
        "start",
        "truth_mcFruitHar",
        "pred_mcFruitHar",
        "persistence_mcFruitHar",
    ]
    # physical units: 0.6 normalised on (0, 0.25) is 0.15 mg m-2 s-1
    assert dump["truth_mcFruitHar"].iloc[0] == pytest.approx(0.15, abs=1e-6)
    assert module._epoch_cache.get("test", []) == []


def test_epoch_end_without_persistence_logs_r2_only(tmp_path: Path) -> None:
    module, rec = _yield_module_for_metrics(tmp_path)
    module._epoch_cache["val"] = [
        {"preds": torch.rand(4, 1, 1), "targets": torch.rand(4, 1, 1)} for _ in range(2)
    ]
    module._log_physical_metrics("val")
    assert "val/phys/r2_mcFruitHar" in rec.values
    assert not any("persistence" in k or "skill" in k for k in rec.values)
    assert not (tmp_path / "test_windows.csv").exists()
