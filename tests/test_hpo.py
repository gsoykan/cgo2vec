"""Tests for the hyperparameter search driver (scripts/hpo.py).

Nothing here trains. The search spaces are sampled, the commands are composed with
Hydra for the naive and the cgo experiments, and the trial reader, the JSONL logs,
``confirm`` planning and ``freeze`` run on synthetic files.
"""

import json
import sys
from pathlib import Path

import optuna
import pytest
import rootutils
import yaml
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

ROOT = rootutils.find_root(indicator=".project-root")
sys.path.insert(0, str(ROOT / "scripts"))

import hpo  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _compose(overrides: list[str]):
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=overrides)
    GlobalHydra.instance().clear()
    return cfg


def _contains(space, value) -> bool:
    if isinstance(space, tuple):
        return space[0] <= value <= space[1]
    return value in space


def test_spaces_are_small() -> None:
    """At most five searched knobs per backbone: 30 trials cannot cover more."""
    for model, space in hpo.SPACES.items():
        assert 2 <= len(space) <= 5, model
        assert "lr" in space
    for key in ("batch_size", "weight_decay", "dropout", "n_heads"):
        assert all(key not in s for s in hpo.SPACES.values()), key


@pytest.mark.parametrize("model", hpo.MODELS)
def test_anchors_lie_in_the_search_space(model: str) -> None:
    """Trials 0 and 1 are enqueued, so every key must exist and be a legal value."""
    space = hpo.SPACES[model]
    for name, anchor in hpo.ANCHORS[model].items():
        assert set(anchor) == set(space), (model, name)
        for k, v in anchor.items():
            assert _contains(space[k], v), (model, name, k, v)


@pytest.mark.parametrize("model", hpo.MODELS)
def test_sampled_points_are_valid(model: str) -> None:
    """d_ff follows d_model, heads follow and divide d_model, patches divide the lookback."""
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(40):
        trial = study.ask()
        params = hpo.suggest(trial, model)
        ov = dict(o.split("=", 1) for o in hpo.param_overrides(model, params))
        assert float(ov["model.optimizer.lr"]) == pytest.approx(params["lr"], rel=1e-5)
        if "d_model" in params:
            d = int(ov["model.net.d_model"])
            assert int(ov["model.net.d_ff"]) == d * params["d_ff_mult"]
            heads = int(ov["model.net.n_heads"])
            assert heads == hpo.n_heads(d)
            assert d % heads == 0
            assert float(ov["model.net.dropout"]) == hpo.DROPOUT
        if "patch" in params:
            patch_len = int(ov["model.net.model_kwargs.patch_len"])
            assert hpo.LOOKBACK % patch_len == 0
            assert int(ov["model.net.model_kwargs.stride"]) * 2 == patch_len
        if "patch_len" in params:
            assert hpo.LOOKBACK % int(ov["model.net.patch_len"]) == 0
        study.tell(trial, 1.0)


@pytest.mark.parametrize("model", hpo.MODELS)
def test_protocol_and_params_compose_for_naive_and_cgo(model: str) -> None:
    """The frozen overrides must resolve for every arm: the cgo width follows d_model."""
    params = hpo.ANCHORS[model]["reference"]
    cmd = hpo.command(model, 0, params)
    assert cmd[:4] == ["uv", "run", "python", "src/train.py"]
    naive_ov = [o for o in cmd[4:] if not o.startswith("hydra.")]
    cfg = _compose(naive_ov)
    assert cfg.seed == hpo.SEED
    assert cfg.data.split_strategy == "chronological"
    assert cfg.data.train_limit == 1
    assert len(cfg.data.csv_paths) == 15
    assert cfg.data.batch_size == 128
    epochs, patience = hpo.BUDGET[model]
    assert cfg.trainer.max_epochs == epochs
    assert cfg.trainer.gradient_clip_val == 0.5
    assert cfg.callbacks.early_stopping.patience == patience
    assert cfg.callbacks.get("model_checkpoint") is None
    assert cfg.test is False
    assert cfg.model.scheduler.patience == 3
    assert cfg.model.scheduler.factor == 0.5
    assert cfg.model.optimizer.lr == pytest.approx(params["lr"])
    assert cfg.model.optimizer.weight_decay == 0.01
    assert cfg.model.net.get("conditioner") is None

    cgo_ov = [f"experiment={hpo.experiment(model, 'cgo')}", *hpo.PROTOCOL]
    cgo_ov += [*hpo.budget_overrides(model), *hpo.param_overrides(model, params)]
    cgo = _compose(cgo_ov)
    out_dim = cgo.model.net.conditioner.out_dim
    if model == "dlinear":
        assert out_dim == cgo.model.net.horizon
    else:
        assert cgo.model.net.d_model == params["d_model"]
        assert out_dim == params["d_model"]


def test_smoke_and_confirmation_runs_live_apart() -> None:
    cmd = hpo.command("dlinear", 3, hpo.ANCHORS["dlinear"]["current"], smoke=True)
    rd = next(o for o in cmd if o.startswith("hydra.run.dir=")).split("=", 1)[1]
    assert rd == "logs/hpo/smoke/dlinear/t003"
    assert "trainer=cpu" in cmd
    assert hpo.record_path("dlinear", smoke=True) != hpo.record_path("dlinear")
    assert hpo.record_path("dlinear", confirm=True) != hpo.record_path("dlinear")

    cmd2 = hpo.command("dlinear", 3, hpo.ANCHORS["dlinear"]["current"], seed=2)
    assert "seed=2" in cmd2
    assert "task_name=hpo_dlinear_t003_s2" in cmd2
    assert "hydra.run.dir=logs/hpo/dlinear/t003-s2" in cmd2


def _fake_trial(rd: Path, val: list[float], obj: list[float]) -> None:
    """A metrics.csv shaped like Lightning's: train and val rows per epoch."""
    path = rd / "csv" / "version_0" / "metrics.csv"
    path.parent.mkdir(parents=True)
    cols = ["epoch", "step", "train/loss_epoch", "val/loss", hpo.OBJECTIVE, "val/r2/tAir"]
    lines = [",".join(cols)]
    for e, (v, o) in enumerate(zip(val, obj, strict=True)):
        lines.append(f"{e},{e * 10},{v * 0.5},,,")
        lines.append(f"{e},{e * 10},,{v},{o},0.5")
    path.write_text("\n".join(lines) + "\n")


def test_read_trial_takes_the_objective_at_the_best_val_loss(tmp_path: Path) -> None:
    rd = tmp_path / "t000"
    _fake_trial(rd, val=[0.9, 0.5, 0.6, 0.7], obj=[12.0, 8.0, 7.0, 9.0])
    res = hpo.read_trial(rd)
    assert res is not None
    assert res["best_epoch"] == 1
    assert res["objective"] == 8.0  # not the lowest RRMSE (7.0): selection is on val/loss
    assert res["epochs"] == 4
    assert res["best_in_last_2"] is False
    assert res["val/r2/tAir"] == 0.5
    assert hpo.read_trial(tmp_path / "missing") is None


def _write_study(model: str, values: dict[int, float], failed: int | None = None) -> None:
    anchors = list(hpo.ANCHORS[model].values())
    with open(hpo.record_path(model), "w") as fh:
        for tid, value in values.items():
            params = anchors[tid] if tid < len(anchors) else {**anchors[1], "lr": 3e-3 / (tid + 1)}
            anchor = list(hpo.ANCHORS[model])[tid] if tid < len(anchors) else None
            attrs = {"id": tid, "anchor": anchor, "epochs": 20, "best_epoch": 10}
            attrs["best_in_last_2"] = False
            rec = {"id": tid, "anchor": anchor, "params": params, "value": value}
            fh.write(json.dumps({**rec, "state": "COMPLETE", "attrs": attrs}) + "\n")
        if failed is not None:
            rec = {"id": failed, "anchor": None, "params": anchors[1], "value": None}
            fh.write(json.dumps({**rec, "state": "FAIL", "attrs": {}}) + "\n")


def test_records_replay_report_and_freeze(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(hpo, "HPO_ROOT", tmp_path)
    model = "dlinear"
    _write_study(model, {0: 9.0, 1: 8.0}, failed=2)
    (tmp_path / model / "t007").mkdir(parents=True)  # a dead job's trial directory

    study = hpo.build_study(model)
    assert len(study.trials) == 3  # the failure is replayed as a penalty, not dropped
    assert study.best_value == 8.0
    assert study.trials[2].value == hpo.FAIL_PENALTY * 9.0
    assert hpo._next_id(model, hpo.load_records(model), tmp_path) == 8

    text = hpo.report(model)
    assert "{'COMPLETE': 2, 'FAIL': 1}" in text
    assert "confirmation" not in text

    path = hpo.freeze(model, out_dir=tmp_path / "frozen")
    doc = yaml.safe_load(path.read_text())
    assert doc["trial"] == 1
    assert doc["chosen_by"].startswith("best single-seed")
    assert doc["params"] == hpo.ANCHORS[model]["current"]
    assert doc["protocol"] == [*hpo.PROTOCOL, *hpo.budget_overrides(model)]
    assert "model.optimizer.lr=0.001" in doc["overrides"]
    assert "data.batch_size=128" in doc["protocol"]


def test_confirm_plans_only_the_missing_seeds_and_freeze_takes_the_mean(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(hpo, "HPO_ROOT", tmp_path)
    model = "itransformer"
    _write_study(model, {0: 9.0, 1: 8.0, 2: 8.1, 3: 12.0})

    # top 2 x seeds (2, 3) = 4 runs owed; the best trial is 1, then 2
    items = hpo.confirm_items(model, top=2, seeds=(2, 3))
    assert [(r["id"], s) for r, s in items] == [(1, 2), (1, 3), (2, 2), (2, 3)]

    # trial 1 was a lucky seed: its other seeds are worse than trial 2's
    conf = [(1, 2, 9.5), (1, 3, 9.7), (2, 2, 8.0), (2, 3, 8.2)]
    with open(hpo.record_path(model, confirm=True), "w") as fh:
        for tid, seed, value in conf[:3]:
            rec = {"id": tid, "seed": seed, "params": {}, "state": "COMPLETE", "value": value}
            fh.write(json.dumps({**rec, "attrs": {}}) + "\n")
    assert [(r["id"], s) for r, s in hpo.confirm_items(model, top=2, seeds=(2, 3))] == [(2, 3)]
    with open(hpo.record_path(model, confirm=True), "a") as fh:
        tid, seed, value = conf[3]
        rec = {"id": tid, "seed": seed, "params": {}, "state": "COMPLETE", "value": value}
        fh.write(json.dumps({**rec, "attrs": {}}) + "\n")
    assert hpo.confirm_items(model, top=2, seeds=(2, 3)) == []

    frame = hpo.confirmation_frame(model)
    assert list(frame["trial"]) == [2, 1]
    assert frame.iloc[0]["mean"] == pytest.approx((8.1 + 8.0 + 8.2) / 3)
    assert frame.iloc[0]["n_seeds"] == 3

    text = hpo.report(model)
    assert "## confirmation" in text

    doc = yaml.safe_load(hpo.freeze(model, out_dir=tmp_path / "frozen").read_text())
    assert doc["trial"] == 2
    assert doc["chosen_by"] == "best mean over 3 seeds"
    assert doc["seeds"] == {1: 8.1, 2: 8.0, 3: 8.2}
    assert doc["mean"] == pytest.approx(8.1)
    assert "model.net.n_heads=4" in doc["overrides"]  # d_model 64 -> 4 heads

    named = yaml.safe_load(hpo.freeze(model, trial=0, out_dir=tmp_path / "f2").read_text())
    assert named["trial"] == 0
    assert "seeds" not in named


def test_workers_share_one_study(tmp_path: Path, monkeypatch) -> None:
    """Worker logs merge into one study; ids, anchors and sampler seeds stay apart."""
    monkeypatch.setattr(hpo, "HPO_ROOT", tmp_path)
    model = "timexer"
    assert hpo.record_path(model, worker=2).name == "timexer.w2.jsonl"
    assert hpo._anchors_for(model, None) == list(hpo.ANCHORS[model].values())
    assert hpo._anchors_for(model, 0) == [hpo.ANCHORS[model]["reference"]]
    assert hpo._anchors_for(model, 1) == [hpo.ANCHORS[model]["current"]]
    assert hpo._anchors_for(model, 5) == []

    anchors = list(hpo.ANCHORS[model].values())
    for worker, tid, value in ((0, 0, 9.0), (1, 100, 8.0), (1, 101, 8.5)):
        rec = {"id": tid, "anchor": None, "params": anchors[worker], "state": "COMPLETE"}
        attrs = {"id": tid, "epochs": 20, "best_epoch": 10, "best_in_last_2": False}
        with open(hpo.record_path(model, worker=worker), "a") as fh:
            fh.write(json.dumps({**rec, "value": value, "attrs": attrs}) + "\n")
    (tmp_path / model / "t102").mkdir(parents=True)  # worker 1's dead trial

    merged = hpo.load_records(model)
    assert [r["id"] for r in merged] == [0, 100, 101]
    assert len(hpo.load_records(model, worker=1)) == 2
    assert len(hpo.build_study(model, worker=3).trials) == 3
    assert hpo._next_id(model, merged, tmp_path, worker=0) == 1
    assert hpo._next_id(model, merged, tmp_path, worker=1) == 103
    assert hpo._next_id(model, merged, tmp_path, worker=2) == 200
    assert hpo.trials_frame(merged).iloc[0]["trial"] == 100
    s0 = hpo.build_study(model, worker=0).sampler._rng.seed
    s1 = hpo.build_study(model, worker=1).sampler._rng.seed
    assert s0 != s1


def test_emitted_experiments_carry_the_frozen_settings(tmp_path: Path) -> None:
    """emit-experiments writes 12 configs; a tuned one carries its frozen overrides."""
    written = hpo.emit_experiments(tmp_path)
    assert len(written) == 30  # 6 forecast + 6 yield + 3 imputation backbones, naive and cgo
    assert {p.name for p in written} >= {
        f"forecast_{m}_{a}.yaml" for m in hpo.EXPERIMENT_MODELS for a in ("naive", "cgo")
    }
    assert "yield_timexer_cgo.yaml" in {p.name for p in written}
    assert "imputation_patchtst_naive.yaml" in {p.name for p in written}
    assert "imputation_timexer_naive.yaml" not in {p.name for p in written}
    doc_y = yaml.safe_load((tmp_path / "yield_dlinear_cgo.yaml").read_text())
    assert doc_y["defaults"][:2] == [
        "/experiment/loco_yield_dlinear_cgo",
        "/experiment/base/optimized_yield",
    ]
    frozen = hpo.load_frozen("itransformer")
    doc = yaml.safe_load((tmp_path / "forecast_itransformer_cgo.yaml").read_text())
    assert doc["defaults"][0] == "/experiment/loco_forecast_itransformer_cgo"
    assert doc["defaults"][1] == "/experiment/base/optimized_forecast"
    assert doc["model"]["optimizer"]["lr"] == pytest.approx(frozen["params"]["lr"], rel=1e-5)
    assert doc["model"]["net"]["d_model"] == frozen["params"]["d_model"]
    assert doc["model"]["net"]["e_layers"] == frozen["params"]["e_layers"]
    control = yaml.safe_load((tmp_path / "forecast_gru_naive.yaml").read_text())
    assert "model" not in control  # the controls take the protocol only
    # the committed copies are the emitted ones
    for p in written:
        assert (hpo.EXPERIMENT_DIR / p.name).read_text() == p.read_text(), p.name


@pytest.mark.parametrize("model", hpo.MODELS)
def test_committed_tuned_experiment_matches_the_frozen_config(model: str) -> None:
    frozen = hpo.load_frozen(model)
    for arm in ("naive", "cgo"):
        cfg = _compose(
            [f"experiment=optimized/forecast_{model}_{arm}", "data.holdout_locations=[cal]"]
        )
        assert cfg.model.optimizer.lr == pytest.approx(frozen["params"]["lr"], rel=1e-5)
        if "d_model" in frozen["params"]:
            assert cfg.model.net.d_model == frozen["params"]["d_model"]
            assert (
                cfg.model.net.d_ff == frozen["params"]["d_model"] * frozen["params"]["d_ff_mult"]
            )
            if arm == "cgo":
                assert cfg.model.net.conditioner.out_dim == frozen["params"]["d_model"]
        if "moving_avg" in frozen["params"]:
            assert cfg.model.net.moving_avg == frozen["params"]["moving_avg"]
