"""Tests for the downstream grid: its definition, driver, collector and Stage B builder.

Nothing here trains. The experiment configs are composed with Hydra, the plan is
checked against the arithmetic in the plan file, and the collector is exercised on a
synthetic ``metrics.csv`` tree.
"""

import csv
import sys
from pathlib import Path

import pytest
import rootutils
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

ROOT = rootutils.find_root(indicator=".project-root")
sys.path.insert(0, str(ROOT / "scripts"))

import build_embedding_grid as beg  # noqa: E402
import collect_grid  # noqa: E402
import grid  # noqa: E402
import prior_design as pdz  # noqa: E402
import run_grid  # noqa: E402
from grid import (  # noqa: E402
    ARMS,
    LOCATIONS,
    NO_VARIANT,
    PRESETS,
    REFERENCE,
    SEEDS,
    TASKS,
    VARIANT_KEYS,
    Job,
    count,
    embedding_version,
    parse_embedding_version,
    parse_task_name,
    plan,
    referenced_versions,
)


# ── definition ────────────────────────────────────────────────────────────────
def test_locations_and_seeds() -> None:
    """15 sites, 20 seeds, none of them zero."""
    assert len(LOCATIONS) == 15
    assert "ams" in LOCATIONS
    assert tuple(range(1, 21)) == SEEDS
    with pytest.raises(ValueError, match="seeds must be >= 1"):
        grid.resolve_seeds("0-3")


def test_plan_counts_match_the_arithmetic() -> None:
    """247 cells: forecast 100, yield 100, imputation 47; x 20 seeds x 15 holdouts."""
    cells = plan(seeds=[1], holdouts=["ams"])
    per_task = {t: n["total"] for t, n in count(cells).items()}
    assert per_task == {"forecast": 100, "yield": 100, "imputation": 47}
    assert len(plan()) == 247 * 20 * 15 == 74_100


def test_presets_plan_the_expected_counts() -> None:
    """smoke 49, main5 3 675 (naive + cgo/reference, seeds 1-5, 15 holdouts), main, full."""
    assert len(plan(**PRESETS["smoke"])) == 49
    assert len(plan(**PRESETS["main"])) == 27_900
    assert len(plan(**PRESETS["full"])) == 74_100
    main5 = plan(**PRESETS["main5"])
    assert len(main5) == 3_675
    assert {t: n["total"] for t, n in count(main5).items()} == {
        "forecast": 1_425,
        "yield": 1_425,
        "imputation": 825,
    }
    assert {j.arm for j in main5} == {"naive", "cgo"}
    assert {j.variant for j in main5 if j.arm == "cgo"} == {REFERENCE}
    assert {j.seed for j in main5} == set(range(1, 6))
    assert {j.holdout for j in main5} == set(LOCATIONS)


def test_run_grid_preset_is_overridden_by_explicit_filters() -> None:
    """--preset main5 --tasks forecast keeps the preset's arms/seeds, narrows the task."""
    import run_grid

    ap = run_grid.build_parser()
    f = run_grid._filters(ap.parse_args(["--preset", "main5", "--tasks", "forecast"]))
    assert f["tasks"] == "forecast"
    assert f["arms"] == ["naive", "cgo"]
    assert f["seeds"] == [1, 2, 3, 4, 5]
    assert "holdouts" not in f
    assert {j.task for j in plan(**f)} == {"forecast"}
    assert run_grid._filters(ap.parse_args(["--seeds", "1"])) == {"seeds": "1"}


def test_arms_follow_the_backbone_capabilities() -> None:
    """No conditioned arms without a prior site; every other backbone gets all four."""
    cells = plan(seeds=[1], holdouts=["ams"])
    arms = {}
    for j in cells:
        arms.setdefault((j.task, j.model), set()).add(j.arm)
    assert arms[("forecast", "timesnet")] == {"naive"}
    assert arms[("forecast", "linear")] == set(ARMS)
    assert arms[("forecast", "gru")] == set(ARMS)
    assert arms[("imputation", "transformer")] == {"naive"}
    assert arms[("imputation", "linear")] == {"naive"}
    assert arms[("imputation", "itransformer")] == set(ARMS)
    assert arms[("yield", "dlinear")] == set(ARMS)


def test_model_filter_skips_tasks_without_that_backbone() -> None:
    """--models gru across all tasks plans forecast and yield cells only; typos still fail."""
    cells = plan(models=["gru"], seeds=[1], holdouts=["ams"])
    assert {j.task for j in cells} == {"forecast", "yield"}
    with pytest.raises(ValueError, match="unknown models"):
        plan(models=["grru"], seeds=[1], holdouts=["ams"])


def test_variants_apply_to_the_cgo_arm_only() -> None:
    """naive carries no variant; random/shuffled always use the reference one."""
    cells = plan(tasks=["forecast"], models=["gru"], seeds=[1], holdouts=["ams"])
    by_arm = {}
    for j in cells:
        by_arm.setdefault(j.arm, set()).add(j.variant)
    assert by_arm["naive"] == {NO_VARIANT}
    assert by_arm["random"] == by_arm["shuffled"] == {REFERENCE}
    assert by_arm["cgo"] == set(VARIANT_KEYS)
    ref_only = plan(
        tasks=["forecast"], models=["gru"], seeds=[1], holdouts=["ams"], variants="reference"
    )
    assert {j.variant for j in ref_only if j.arm == "cgo"} == {REFERENCE}


def test_task_name_round_trips_and_stays_flat() -> None:
    """The flat task_name parses back to the job; the run dir nests under logs/grid."""
    job = Job("imputation", "patchtst", "shuffled", REFERENCE, "cal", 7)
    name = job.task_name("dg3")
    assert "/" not in name
    assert parse_task_name(name) == ("dg3", job)
    assert job.run_dir("dg3").relative_to(grid.LOG_ROOT).as_posix() == (
        f"dg3/imputation/patchtst/shuffled/{REFERENCE}/cal/all/full/s7"
    )
    sited = Job("forecast", "patchtst", "cgo", REFERENCE, grid.NO_HOLDOUT, 2, "ams+kir", 0.33)
    assert parse_task_name(sited.task_name("a")) == ("a", sited)
    assert sited.run_dir("a").relative_to(grid.LOG_ROOT).as_posix().endswith("/ams+kir/tl0.33/s2")
    assert parse_embedding_version(embedding_version("plain-w6", 3)) == ("plain-w6", 3)


def test_overrides_per_arm() -> None:
    """The exact Hydra override strings each arm trains with."""
    common = [
        "seed=2",
        "callbacks.model_checkpoint.save_last=false",
        "data.holdout_locations=[cal]",
    ]
    ov = Job("forecast", "gru", "naive", NO_VARIANT, "cal", 2).overrides("p")
    assert ov[0] == "experiment=loco_forecast_gru_naive"
    assert all(c in ov for c in common)
    assert not any(o.startswith(("model.net.conditioner", "++")) for o in ov)

    ov = Job("forecast", "gru", "cgo", "plain-w6", "cal", 2).overrides("p")
    assert ov[0] == "experiment=loco_forecast_gru_cgo"
    assert "model.net.conditioner.lookup.version=grid-plain-w6-s42" in ov

    ov = Job("forecast", "gru", "random", REFERENCE, "cal", 2).overrides("p")
    assert "model.net.conditioner.lookup.version=grid-imports-base-s42" in ov
    assert "++model.net.conditioner.lookup.random_seed=2" in ov

    ov = Job("forecast", "gru", "shuffled", REFERENCE, "cal", 2).overrides("p")
    assert "++model.net.conditioner.shuffle_seed=2" in ov

    pooled = Job("forecast", "gru", "naive", NO_VARIANT, grid.NO_HOLDOUT, 2).overrides("p")
    assert "data.split_strategy=chronological" in pooled
    assert not any(o.startswith("data.holdout_locations") for o in pooled)

    smoke = Job("forecast", "gru", "naive", NO_VARIANT, "ams", 2).overrides("p", smoke=True)
    assert "trainer=cpu" in smoke
    assert "trainer.max_epochs=1" in smoke


def test_referenced_versions_cover_every_conditioned_cell() -> None:
    """Every Stage B dir a job set reads, so the driver can refuse before submitting."""
    cells = plan(tasks=["forecast"], models=["gru"], seeds=[1], holdouts=["ams"])
    assert referenced_versions(cells) == {embedding_version(k) for k in VARIANT_KEYS}
    naive_only = plan(
        tasks=["forecast"], models=["gru"], arms=["naive"], seeds=[1], holdouts=["ams"]
    )
    assert referenced_versions(naive_only) == set()


# ── experiment configs ────────────────────────────────────────────────────────
def _every_experiment() -> list[tuple[str, str, str, str]]:
    return [
        (t.key, m.key, arm, m.experiment(arm))
        for t in TASKS.values()
        for m in t.models
        for arm in ("naive", "cgo")
        if m.experiment(arm) is not None
    ]


def test_every_grid_experiment_config_exists() -> None:
    """49 experiment files, one per (task, model, naive|cgo) the grid can run."""
    exps = _every_experiment()
    assert len(exps) == 49
    for _, _, _, exp in exps:
        assert (ROOT / "configs" / "experiment" / f"{exp}.yaml").is_file(), exp


@pytest.mark.parametrize(("task", "model", "arm", "exp"), _every_experiment())
def test_grid_experiment_composes(task: str, model: str, arm: str, exp: str) -> None:
    """Each experiment composes with a named holdout, and the arm is what it says."""
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={exp}", "data.holdout_locations=[cal]"],
        )
    assert cfg.data.split_strategy == "by_location"
    assert list(cfg.data.holdout_locations) == ["cal"]
    # yield runs on the eight sites whose crop survives the season (docs/yield-task.md)
    assert len(cfg.data.csv_paths) == (8 if task == "yield" else 15)
    assert cfg.callbacks.model_checkpoint.save_last is False
    cond = cfg.model.net.get("conditioner")
    if arm == "naive":
        assert cond is None
    else:
        assert cond._target_.endswith("OntologyConditioner")
    expected_task = {"forecast": "forecast", "yield": "yield", "imputation": "imputation"}[task]
    assert cfg.data.task == expected_task
    GlobalHydra.instance().clear()


# ── Stage B builder ───────────────────────────────────────────────────────────
def test_build_embedding_grid_overrides() -> None:
    """Each variant maps to the right rdf2vec.yaml overrides and output dir."""
    cmd = beg.command("plain-w6", 42)
    assert "embeddings.imports=[]" in cmd
    assert "embeddings.params.window=6" in cmd
    assert any(c.endswith("/rdf2vec/grid-plain-w6-s42") for c in cmd)
    cmd = beg.command("imports-base", 1)
    assert "embeddings.imports=[]" not in cmd
    assert "seed=1" in cmd
    assert any(
        "skip_predicates" in c and "rdf-syntax-ns#type" in c
        for c in beg.command("imports-notype", 42)
    )
    assert any("rdf-schema#label" in c for c in beg.command("plain-filter", 42))
    cells = beg.plan(VARIANT_KEYS, [42], [1, 2])
    assert len(cells) == 10
    assert cells[-2:] == [(REFERENCE, 1), (REFERENCE, 2)]


# ── collector on a synthetic log tree ─────────────────────────────────────────
def _write_metrics(run_dir: Path, version: int, rows: list[dict]) -> None:
    d = run_dir / "csv" / f"version_{version}"
    d.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r})
    with open(d / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _fake_tree(log_root: Path, prefix: str) -> list[Job]:
    """naive and cgo/reference for two models, two seeds, two holdouts; cgo always better."""
    jobs = plan(
        tasks=["forecast"],
        models=["gru", "linear"],
        arms=["naive", "cgo"],
        variants="reference",
        seeds=[1, 2],
        holdouts=["ams", "cal"],
    )
    for j in jobs:
        base = 1.0 + 0.1 * j.seed + 0.01 * (j.holdout == "cal")
        val = base - (0.2 if j.arm == "cgo" else 0.0)
        rows = [
            {"epoch": 0, "step": 1, "train/loss": 0.5, "train/gate_alpha": 0.1},
            {
                "epoch": 0,
                "step": 2,
                "test/loss": val / 10,
                "test/phys/rrmse_tAir": val,
                "test/r2/tAir": 1 - val / 10,
                "test/phys/rmse_tAir": val * 0.2,
            },
        ]
        _write_metrics(j.run_dir(prefix, log_root), 0, rows)
    return jobs


def test_completed_metrics_picks_the_highest_version_with_a_test_row(tmp_path: Path) -> None:
    """A crashed retry (no test row) does not hide the earlier completed run."""
    run = tmp_path / "run"
    _write_metrics(run, 0, [{"epoch": 0, "train/loss": 1.0, "test/loss": 0.3}])
    _write_metrics(run, 1, [{"epoch": 0, "train/loss": 1.0}])
    assert grid.completed_metrics(run) == run / "csv" / "version_0" / "metrics.csv"
    _write_metrics(run, 2, [{"epoch": 0, "train/loss": 1.0, "test/loss": 0.2}])
    assert grid.completed_metrics(run) == run / "csv" / "version_2" / "metrics.csv"
    assert grid.completed_metrics(tmp_path / "nowhere") is None


def test_is_done_and_emit_skip_completed_jobs(tmp_path: Path) -> None:
    """A job whose run dir reached the test stage counts as done."""
    jobs = _fake_tree(tmp_path, "t")
    assert all(j.is_done("t", tmp_path) for j in jobs)
    assert not Job("forecast", "tcn", "naive", NO_VARIANT, "ams", 1).is_done("t", tmp_path)


def test_collector_scan_summarize_and_pair(tmp_path: Path) -> None:
    """The long table, the per-cell summary and the paired contrast agree with the fake data."""
    jobs = _fake_tree(tmp_path, "t")
    df = collect_grid.scan("t", tmp_path)
    assert len(df) == len(jobs) == 16
    assert set(df.columns) >= {
        "task",
        "model",
        "arm",
        "variant",
        "holdout",
        "seed",
        "test/phys/rrmse_tAir",
        "test/r2/tAir",
        "test/phys/rmse_tAir",
    }

    summary = collect_grid.summarize(df)
    row = summary[
        (summary.model == "gru")
        & (summary.arm == "naive")
        & (summary.metric == "test/phys/rrmse_tAir")
    ]
    assert int(row["n"].iloc[0]) == 4
    assert int(row["n_seeds"].iloc[0]) == 2
    assert int(row["n_holdouts"].iloc[0]) == 2

    con = collect_grid.contrasts(df)
    c = con[
        (con.contrast == "naive -> cgo")
        & (con.model == "linear")
        & (con.metric == "test/phys/rrmse_tAir")
    ]
    assert int(c["n_pairs"].iloc[0]) == 4
    assert c["delta_mean"].iloc[0] == pytest.approx(-0.2)
    assert c["win_rate"].iloc[0] == 1.0

    per = collect_grid.per_holdout(df)
    assert set(per.holdout) == {"ams", "cal"}
    assert (
        per[(per.model == "gru") & (per.arm == "cgo") & (per.holdout == "cal")]["n_seeds"].iloc[0]
        == 2
    )


def test_collector_completeness_lists_missing_jobs(tmp_path: Path) -> None:
    """Expected-but-absent runs come back in the driver's --from format."""
    jobs = _fake_tree(tmp_path, "t")
    extra = Job("forecast", "gru", "random", REFERENCE, "ams", 1)
    df = collect_grid.scan("t", tmp_path)
    table, missing = collect_grid.completeness(df, [*jobs, extra])
    assert missing == [extra]
    assert int(table[table.arm == "random"]["found"].iloc[0]) == 0
    assert int(table[(table.arm == "cgo") & (table.model == "gru")]["found"].iloc[0]) == 4


def test_run_grid_emit_and_from_round_trip(tmp_path: Path, monkeypatch) -> None:
    """--emit writes task_name + overrides; --from parses them back into commands."""
    import run_grid

    jobs = plan(tasks=["forecast"], models=["gru"], arms=["naive"], seeds=[1], holdouts=["ams"])
    out = tmp_path / "jobs.txt"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for j in jobs:
            fh.write(j.task_name("p") + "\t" + " ".join(j.overrides("p")) + "\n")
    items = run_grid._read_jobfile(out, 0, None)
    assert len(items) == 1
    name, cmd, run_dir = items[0]
    assert name == jobs[0].task_name("p")
    assert cmd[:4] == ["uv", "run", "python", "src/train.py"]
    assert "experiment=loco_forecast_gru_naive" in cmd
    assert run_dir == ROOT / jobs[0].run_dir("p").relative_to(ROOT)
    assert run_grid._read_jobfile(out, 1, 4) == []


def test_shards_partition_the_job_list() -> None:
    """``--shard K/N`` slices are disjoint and together cover every line once."""
    items = list(range(11))
    parts = [run_grid.shard(items, f"{k}/3") for k in range(3)]
    assert sorted(x for p in parts for x in p) == items
    assert run_grid.shard(items, None) == items
    with pytest.raises(ValueError, match="0 <= K < N"):
        run_grid.shard(items, "3/3")


def test_concurrent_runs_are_pinned_round_robin_to_gpus(monkeypatch) -> None:
    """With two visible GPUs and four slots, no GPU ever holds more than two runs."""
    import threading
    import time as _time

    monkeypatch.setattr(run_grid, "visible_gpus", lambda: ["0", "1"])
    live: dict[str, int] = {"0": 0, "1": 0}
    peak: dict[str, int] = {"0": 0, "1": 0}
    lock = threading.Lock()

    def fake_run_one(name, cmd, run_dir, purge_ckpt, log_to, gpu=None):
        with lock:
            live[gpu] += 1
            peak[gpu] = max(peak[gpu], live[gpu])
        _time.sleep(0.01)
        with lock:
            live[gpu] -= 1
        return 0

    monkeypatch.setattr(run_grid, "_run_one", fake_run_one)
    items = [(f"t{i}", ["true"], None) for i in range(12)]
    assert run_grid._run_many(items, jobs=4, purge_ckpt=False, log_dir=None) == []
    assert peak == {"0": 2, "1": 2}


def test_single_gpu_runs_are_not_pinned(monkeypatch) -> None:
    """One or no GPU: leave CUDA_VISIBLE_DEVICES alone."""
    monkeypatch.setattr(run_grid, "visible_gpus", lambda: ["0"])
    seen = []
    monkeypatch.setattr(run_grid, "_run_one", lambda *a, gpu=None, **k: seen.append(gpu) or 0)
    run_grid._run_many([("t", ["true"], None)] * 3, jobs=2, purge_ckpt=False, log_dir=None)
    assert seen == [None, None, None]


def test_sites_and_train_limit_become_data_overrides() -> None:
    """A sited job loads only its CSVs; a limited one sets data.train_limit; defaults add nothing."""
    ov = Job(
        "forecast", "patchtst", "cgo", REFERENCE, grid.NO_HOLDOUT, 2, "ams+kir", 0.33
    ).overrides("p")
    csvs = next(o for o in ov if o.startswith("data.csv_paths="))
    assert csvs == (
        "data.csv_paths=[${paths.data_dir}/world-sim/referenceSetting/ams_hps_referenceSetting.csv,"
        "${paths.data_dir}/world-sim/referenceSetting/kir_hps_referenceSetting.csv]"
    )
    assert "data.train_limit=0.33" in ov
    plain = Job("forecast", "patchtst", "cgo", REFERENCE, grid.NO_HOLDOUT, 2).overrides("p")
    assert not any(o.startswith(("data.csv_paths", "data.train_limit")) for o in plain)


@pytest.mark.parametrize(
    ("preset", "n", "limits", "tasks"),
    [
        ("fast_rq1", 234, {0.1}, {"forecast", "imputation", "yield"}),
        ("fast_rq2", 150, {0.33}, {"forecast"}),
        ("fast_rq3", 90, {0.02, 0.33, 1.0}, {"forecast"}),
        ("full_rq1", 390, {None}, {"forecast", "imputation", "yield"}),
        ("full_rq2", 500, {None}, {"forecast"}),
        ("full_rq3", 300, {0.1, 0.33}, {"forecast"}),
        ("tuned_rq1", 180, {None}, {"forecast"}),
        ("tuned_rq2", 250, {None}, {"forecast"}),
        ("tuned_rq3", 200, {0.02, 0.05, 0.1, 0.33}, {"forecast"}),
        ("tuned_rq1_yield", 720, {None}, {"yield"}),
        ("tuned_rq1_imputation", 90, {None}, {"imputation"}),
    ],
)
def test_research_question_presets(preset: str, n: int, limits: set, tasks: set) -> None:
    """Each RQ preset plans its budgeted run count (yield: by held-out healthy site)."""
    jobs = grid.plan(**grid.PRESETS[preset])
    assert len(jobs) == n
    assert {j.sites for j in jobs} == {grid.ALL_SITES}
    if preset == "tuned_rq1_yield":
        assert {j.holdout for j in jobs} == set(grid._YIELD_HOLDOUTS) <= set(grid.YIELD_SITES)
        assert {j.model for j in jobs} == set(grid._RQ1_MODELS["forecast"])
    if preset == "tuned_rq1_imputation":
        assert {j.model for j in jobs} == {"dlinear", "itransformer", "patchtst"}
    assert {j.seed for j in jobs} == ({1, 2, 3} if preset.startswith("fast_") else {1, 2, 3, 4, 5})
    assert {j.train_limit for j in jobs} == limits
    assert {j.task for j in jobs} == tasks
    cgo_variants = {j.variant for j in jobs if j.arm == "cgo"}
    if "rq1" in preset:
        assert cgo_variants == set(grid.METHOD_VARIANTS)
        assert {j.arm for j in jobs} == set(grid.ARMS)
        per_task = {t: {j.model for j in jobs if j.task == t} for t in tasks}
        if "imputation" in per_task:
            assert per_task["imputation"] == {"dlinear", "itransformer", "patchtst"}
        if "yield" in per_task and preset == "fast_rq1":
            assert per_task["yield"] == {"itransformer", "patchtst", "gru", "linear"}
        if "forecast" in per_task:
            assert {"gru", "linear"} <= per_task["forecast"]  # the negative controls
    else:
        assert cgo_variants == {REFERENCE, "owl2vec-base"}
    if preset.endswith("rq2"):
        assert {j.arm for j in jobs} == set(grid.ARMS)  # random and shuffled both present
        assert {j.holdout for j in jobs} == set(grid._RQ_SITES)
    if preset.endswith(("rq1", "rq2", "rq3", "rq1_yield", "rq1_imputation")) and "rq1" in preset:
        assert {j.arm for j in jobs} == set(grid.ARMS)
    # Only the fast family carries speed overrides, and every fast run gets them.
    assert (preset in grid.PRESET_EXTRA) == preset.startswith("fast_")
    # Only the tuned family trains the optimized experiment configs.
    assert (preset in grid.PRESET_EXPERIMENTS) == preset.startswith("tuned_")


# ── the optimized experiment set (configs/experiment/optimized/) ───────────────
_TUNED_FORECAST = grid._RQ1_MODELS["forecast"]


def test_experiment_name_routes_to_the_optimized_set() -> None:
    assert grid.experiment_name("loco_forecast_gru_naive") == "loco_forecast_gru_naive"
    assert grid.experiment_name("loco_forecast_gru_naive", "loco") == "loco_forecast_gru_naive"
    assert (
        grid.experiment_name("loco_forecast_timexer_cgo", "optimized")
        == "optimized/forecast_timexer_cgo"
    )
    with pytest.raises(ValueError, match="experiment_set"):
        grid.experiment_name("loco_forecast_gru_naive", "fast")
    job = Job("forecast", "patchtst", "cgo", REFERENCE, grid.NO_HOLDOUT, 2)
    assert "experiment=loco_forecast_patchtst_cgo" in job.overrides("p")
    tuned = job.overrides("p", experiment_set="optimized")
    assert "experiment=optimized/forecast_patchtst_cgo" in tuned
    assert "trainer.max_epochs=15" not in tuned  # the protocol lives in the config


_TUNED_TASKS = {
    "forecast": _TUNED_FORECAST,
    "yield": _TUNED_FORECAST,
    "imputation": ["dlinear", "itransformer", "patchtst"],
}


def test_every_tuned_experiment_config_exists() -> None:
    """Thirty files: six forecast and six yield backbones, three imputation ones, naive and cgo."""
    for task, models in _TUNED_TASKS.items():
        for model in models:
            for arm in ("naive", "cgo"):
                exp = grid.experiment_name(f"loco_{task}_{model}_{arm}", "optimized")
                assert (ROOT / "configs" / "experiment" / f"{exp}.yaml").is_file(), exp
    assert len(list((ROOT / "configs" / "experiment" / "optimized").glob("*.yaml"))) == 30


@pytest.mark.parametrize("task", ["yield", "imputation"])
@pytest.mark.parametrize("arm", ["naive", "cgo"])
def test_tuned_yield_and_imputation_experiments_compose(task: str, arm: str) -> None:
    """The protocol lands on the other tasks too, with the task's own data settings intact."""
    for model in _TUNED_TASKS[task]:
        exp = grid.experiment_name(f"loco_{task}_{model}_{arm}", "optimized")
        cfg = _compose_loco(exp)
        assert cfg.data.task == task
        assert cfg.trainer.max_epochs == 50
        assert cfg.trainer.precision == "bf16-mixed"
        assert cfg.callbacks.early_stopping.patience == 15
        assert cfg.data.batch_size == 128
        assert cfg.model.scheduler.patience == 3
        assert (cfg.model.net.get("conditioner") is None) == (arm == "naive")
        if task == "yield":
            assert cfg.data.stride == 1
            assert cfg.data.channels == "gt_base_crop_harvest"
            assert cfg.model.net.num_channels == 28
            assert list(cfg.model.net.target_indices) == [11]
            assert len(cfg.data.csv_paths) == 8
        else:
            assert cfg.data.stride == 12
            assert cfg.data.missing_pattern == "block"


def _compose_loco(exp: str):
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={exp}", "data.holdout_locations=[cal]"],
        )
    GlobalHydra.instance().clear()
    return cfg


@pytest.mark.parametrize("model", _TUNED_FORECAST)
@pytest.mark.parametrize("arm", ["naive", "cgo"])
def test_tuned_experiment_composes(model: str, arm: str) -> None:
    """The optimized config layers the protocol on the loco cell and keeps the split free."""
    exp = grid.experiment_name(f"loco_forecast_{model}_{arm}", "optimized")
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={exp}", "data.holdout_locations=[cal]"],
        )
    GlobalHydra.instance().clear()
    assert cfg.task_name == exp.replace("/", "_")
    assert cfg.data.split_strategy == "by_location"
    assert list(cfg.data.holdout_locations) == ["cal"]
    assert cfg.data.train_limit is None
    assert cfg.data.batch_size == 128
    assert cfg.trainer.max_epochs == 50
    assert cfg.trainer.gradient_clip_val == 0.5
    assert cfg.trainer.precision == "bf16-mixed"
    assert cfg.callbacks.early_stopping.patience == 15
    assert cfg.model.optimizer.weight_decay == 0.01
    assert cfg.model.scheduler.patience == 3
    assert cfg.test is True
    cond = cfg.model.net.get("conditioner")
    assert (cond is None) == (arm == "naive")
    if model in ("gru", "linear"):  # the controls keep their own model config
        plain = _compose_loco(f"loco_forecast_{model}_{arm}")
        assert cfg.model.optimizer.lr == plain.model.optimizer.lr
        assert cfg.model.net == plain.model.net


def test_method_variants_select_the_lookup_methods() -> None:
    """owl2vec and concat cells read the reference tag under each method's directory."""
    base = ("forecast", "patchtst", "cgo")
    rdf = Job(*base, REFERENCE, grid.NO_HOLDOUT, 1).overrides("p")
    owl = Job(*base, "owl2vec-base", grid.NO_HOLDOUT, 1).overrides("p")
    both = Job(*base, "both-concat", grid.NO_HOLDOUT, 1).overrides("p")
    tag = f"model.net.conditioner.lookup.version={embedding_version(REFERENCE)}"
    assert tag in rdf
    assert tag in owl
    assert tag in both
    assert not any(o.startswith("model.net.conditioner.lookup.methods") for o in rdf)
    assert "model.net.conditioner.lookup.methods=[owl2vec]" in owl
    assert "model.net.conditioner.lookup.mode=single" in owl
    assert "model.net.conditioner.lookup.methods=[rdf2vec,owl2vec]" in both
    assert "model.net.conditioner.lookup.mode=concat" in both
    # the builder knows which directories each variant needs, and that concat is not a build
    assert [d.parent.name for d in beg.output_dirs("owl2vec-base", 42)] == ["owl2vec"]
    assert [d.parent.name for d in beg.output_dirs("both-concat", 42)] == ["rdf2vec", "owl2vec"]
    assert beg.buildable("owl2vec-base")
    assert not beg.buildable("both-concat")
    assert "embeddings=owl2vec" in beg.command("owl2vec-base", 42)
    with pytest.raises(ValueError, match="not built"):
        beg.command("both-concat", 42)


def test_models_filter_can_differ_per_task() -> None:
    """A {task: models} filter picks backbones per task; a list applies to every task."""
    jobs = grid.plan(
        tasks=["forecast", "yield"],
        models={"forecast": ["gru", "linear"], "yield": ["gru"]},
        arms=["naive"],
        seeds=[1],
        holdouts=[grid.NO_HOLDOUT],
    )
    assert {(j.task, j.model) for j in jobs} == {
        ("forecast", "gru"),
        ("forecast", "linear"),
        ("yield", "gru"),
    }
    with pytest.raises(ValueError, match="unknown models"):
        grid.plan(models={"forecast": ["nope"]})


def test_extra_overrides_are_appended_and_emitted(tmp_path: Path, monkeypatch) -> None:
    """--extra lands on every command and in jobs.json; --from replays it unchanged."""
    monkeypatch.setattr(grid, "LOG_ROOT", tmp_path / "logs")
    monkeypatch.chdir(ROOT)
    out = tmp_path / "jobs.txt"
    ap = run_grid.build_parser()
    args = ap.parse_args(
        [
            "--preset",
            "fast_rq1",
            "--models",
            "patchtst",
            "--arms",
            "naive",
            "--seeds",
            "1",
            "--extra",
            "data.stride=24 trainer.max_epochs=15",
            "--emit",
            str(out),
        ]
    )
    monkeypatch.setattr(sys, "argv", ["run_grid.py"])
    monkeypatch.setattr(run_grid, "build_parser", lambda: _FixedParser(args))
    assert run_grid.main() == 0
    line = out.read_text().splitlines()[0]
    # The preset's own overrides come first, the command line's last (in Hydra, last wins).
    preset_extra = grid.PRESET_EXTRA["fast_rq1"]
    assert line.endswith(" ".join(preset_extra) + " data.stride=24 trainer.max_epochs=15")
    import json as _json

    assert _json.loads(out.with_suffix(".json").read_text())["extra"] == [
        *preset_extra,
        "data.stride=24",
        "trainer.max_epochs=15",
    ]
    items = run_grid._read_jobfile(out, 0, None)
    assert items[0][1][-2:] == ["data.stride=24", "trainer.max_epochs=15"]


class _FixedParser:
    """Stand-in for build_parser() that returns pre-parsed args."""

    def __init__(self, args) -> None:
        self.args = args

    def parse_args(self):
        return self.args


# ── the prior-design factorial (scripts/prior_design.py) ─────────────────────
def test_prior_design_plan_counts_and_overrides() -> None:
    """Eight designs; naive runs once under the base design; each knob adds its override."""
    cells = pdz.plan_designs()
    # 3 models x 3 seeds: naive 9 once; random+shuffled+cgo = 27 per design x 8 designs
    assert len(cells) == 9 + 27 * 8 == 225
    assert {c.design.key for c in cells if c.job.arm == "naive"} == {pdz.BASE.key}
    assert len({c.design.key for c in cells}) == 8

    full = pdz.Design.parse("new-ctr-cat")
    ov = full.overrides
    assert any(o.startswith("data.mapping_path=") and "v0.3" in o for o in ov)
    assert "++model.net.conditioner.center=true" in ov
    assert "model.net.conditioner.role_reduction=concat" in ov
    base = pdz.BASE.overrides
    assert any(o.startswith("data.mapping_path=") and "v0.1" in o for o in base)
    assert "++model.net.conditioner.center=false" in base
    assert "model.net.conditioner.role_reduction=sum" in base
    assert full.with_knob("center", "raw").key == "new-raw-cat"
    with pytest.raises(ValueError, match="unknown design"):
        pdz.Design.parse("new-raw-max")

    # a design's job keeps the grid layout under its own prefix, and its task name parses back
    c = next(c for c in cells if c.design == full and c.job.arm == "cgo")
    prefix, job = grid.parse_task_name(c.task_name("pd"))
    assert prefix == "pd-new-ctr-cat"
    assert job == c.job
    assert c.run_dir("pd").parts[-9] == "pd-new-ctr-cat"
    # extras: every arm gets --extra, only the conditioned arms get --extra-conditioned
    naive = next(c for c in cells if c.job.arm == "naive")
    ov = naive.overrides("pd", extra=["trainer=cpu"], extra_conditioned=["x.y=1"])
    assert "trainer=cpu" in ov
    assert "x.y=1" not in ov
    assert "x.y=1" in c.overrides("pd", extra=["trainer=cpu"], extra_conditioned=["x.y=1"])
    assert pdz.plan_designs([full], models=["gru"], seeds=[1], arms=["cgo"])[0].design == full


def _fake_design_tree(log_root: Path, prefix: str) -> None:
    """cgo under every design plus naive/random under the base one; each knob 'helps' by a fixed step."""
    gain = {"mapping": 0.1, "center": 0.2, "reduction": 0.4}
    for c in pdz.plan_designs(models=["gru"], seeds=[1, 2], arms=["naive", "random", "cgo"]):
        d, j = c.design, c.job
        val = 2.0 + 0.1 * j.seed
        if j.arm == "cgo":
            val -= sum(gain[k] for k, (lo, hi) in pdz.KNOBS.items() if getattr(d, k) == hi)
        elif j.arm == "random":
            val -= 0.05
        rows = [
            {"epoch": 0, "step": 1, "train/loss": 0.5},
            {"epoch": 0, "step": 2, "test/loss": val / 10, "test/phys/rrmse_tAir": val},
        ]
        _write_metrics(c.run_dir(prefix, log_root), 0, rows)


def test_prior_design_collector_builds_the_ladder(tmp_path: Path) -> None:
    """Rungs recover each knob's step, the main effects pool them, naive is paired into every design."""
    _fake_design_tree(tmp_path, "pd")
    df = pdz.scan_designs("pd", tmp_path)
    # 8 designs x (cgo 2 + random 2) + naive 2, then naive copied into the 7 other designs
    assert len(df) == 8 * 4 + 2 + 7 * 2
    assert set(df.design) == set(pdz.DESIGN_KEYS)

    lad = pdz.ladder(df)
    h = lad[lad.metric == "test/phys/rrmse_tAir"]

    def delta(contrast: str) -> float:
        r = h[h.contrast == contrast]
        assert len(r) == 1, contrast
        return float(r["delta_mean"].iloc[0])

    assert delta("mapping: old-raw-sum -> new-raw-sum") == pytest.approx(-0.1)
    assert delta("center: new-raw-cat -> new-ctr-cat") == pytest.approx(-0.2)
    assert delta("reduction: old-ctr-sum -> old-ctr-cat") == pytest.approx(-0.4)
    assert delta("all: old-raw-sum -> new-ctr-cat") == pytest.approx(-0.7)
    me = h[h.contrast == "reduction: sum -> cat (main effect)"]
    assert int(me["n_pairs"].iloc[0]) == 4 * 2  # four settings of the other knobs x two seeds
    assert float(me["delta_mean"].iloc[0]) == pytest.approx(-0.4)
    assert delta("naive -> cgo @ new-ctr-cat") == pytest.approx(-0.7)
    assert delta("random -> cgo @ old-raw-sum") == pytest.approx(0.05)
    assert set(h.rung) >= {
        "mapping",
        "center",
        "reduction",
        "all",
        "main effect",
        "rq1 @ old-raw-sum",
    }

    md = pdz.markdown(pdz.summarize_designs(df), lad, "pd")
    assert "| gru |" in md
    assert "new-ctr-cat" in md
