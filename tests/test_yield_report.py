"""The yield report: stages, scores, summaries and contrasts on synthetic window dumps."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rootutils

ROOT = rootutils.find_root(indicator=".project-root")
sys.path.insert(0, str(ROOT / "scripts"))

import grid  # noqa: E402
import yield_report as yr  # noqa: E402


def test_stage_follows_the_horizon_start() -> None:
    start = pd.Series([0, 24 * 59 - yr.LOOKBACK_STEPS, 24 * 60 - yr.LOOKBACK_STEPS, 24 * 300])
    assert yr.stage_of(start).tolist() == [
        "establishment",
        "establishment",
        "production",
        "late season",
    ]


def test_scores_against_persistence() -> None:
    truth = np.array([0.2, 0.22, 0.24, 0.26])
    w = pd.DataFrame(
        {
            "truth_mcFruitHar": truth,
            "pred_mcFruitHar": truth + 0.01,
            "persistence_mcFruitHar": truth + 0.02,
        }
    )
    s = yr.scores(w)
    assert s["skill"] == pytest.approx(0.5)
    assert s["rrmse"] == pytest.approx(100 * 0.01 / truth.mean())
    assert s["rrmse_persistence"] == pytest.approx(2 * s["rrmse"])
    assert 0 < s["r2"] < 1
    assert s["n"] == 4


def _write_dump(job: grid.Job, prefix: str, root: Path, bias: float) -> None:
    rd = job.run_dir(prefix, root)
    rd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(job.seed)
    start = np.arange(0, 24 * 330, 24)
    day = (start + yr.LOOKBACK_STEPS) / 24
    truth = np.where(day < 60, 0.1 + 0.002 * day, 0.22)
    pd.DataFrame(
        {
            "series": 0,
            "start": start,
            "truth_mcFruitHar": truth,
            "pred_mcFruitHar": truth + bias + rng.normal(0, 0.002, len(start)),
            "persistence_mcFruitHar": truth + 0.02,
        }
    ).to_csv(rd / "test_windows.csv", index=False)


def test_collect_summary_and_contrasts(tmp_path: Path, monkeypatch) -> None:
    prefix = "tuned_rq1_yield"
    monkeypatch.setitem(
        grid.PRESETS,
        prefix,
        {
            "tasks": ["yield"],
            "models": ["itransformer", "gru"],
            "arms": ["naive", "random", "shuffled", "cgo"],
            "variants": [grid.REFERENCE],
            "seeds": [1, 2, 3],
            "holdouts": ["ams", "kir"],
        },
    )
    jobs = grid.plan(**grid.PRESETS[prefix])
    assert len(jobs) == 2 * 4 * 3 * 2
    bias = {"naive": 0.010, "random": 0.006, "shuffled": 0.006, "cgo": 0.006}
    for j in jobs:
        if j.arm == "cgo" and j.seed == 3 and j.model == "gru":
            continue  # one run missing: the collector must cope
        _write_dump(j, prefix, tmp_path, bias[j.arm])
    df = yr.collect(prefix, tmp_path)
    assert set(df.stage) == {"all", "establishment", "production", "late season"}
    assert len(df[df.stage == "all"]) == len(jobs) - 2  # the skipped run, at both holdouts
    assert set(df.handling) == {"A cross-channel", "C absorbable"}

    s = yr.summary(df)
    naive = s[(s.model == "itransformer") & (s.cell == "naive")].iloc[0]
    rnd = s[(s.model == "itransformer") & (s.cell == "random")].iloc[0]
    assert naive.n == 6  # 2 sites x 3 seeds
    assert rnd.rrmse < naive.rrmse
    assert rnd.skill > naive.skill > 0  # both beat the 0.02 persistence error

    c = yr.contrasts(df)
    ident = c[(c.model == "itransformer") & (c.contrast.str.startswith("identity"))].iloc[0]
    assert ident.n_pairs == 6
    assert ident.mean_diff < 0
    assert ident.p_t < 0.05
    content = c[(c.model == "itransformer") & (c.contrast.str.startswith("content"))].iloc[0]
    assert abs(content.mean_diff) < 0.5  # cgo and shuffled share the bias: noise only

    text = yr.report(df)
    assert "## establishment" in text
    assert "## contrasts" in text
    assert "C absorbable" in text
    assert (
        yr.main(
            ["--prefix", prefix, "--log-root", str(tmp_path), "--markdown", str(tmp_path / "r.md")]
        )
        == 0
    )
    assert (tmp_path / "r.md").is_file()
