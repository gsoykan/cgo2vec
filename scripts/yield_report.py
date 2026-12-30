"""The yield report: per site, per crop stage, against persistence (docs/yield-task.md).

Every yield run of the grid writes ``test_windows.csv`` into its run directory (one row
per test window: ``series``, ``start``, and the physical ``truth_``, ``pred_`` and
``persistence_`` of each target). Under the by-site split the test set is the held-out
site's whole season, so this script can report the metrics the epoch-level log cannot:
per crop stage, with the stage read off the window's position in the season.

    uv run python scripts/yield_report.py --prefix tuned_rq1_yield
    uv run python scripts/yield_report.py --prefix tuned_rq1_yield --markdown docs/yield-results.md --csv outputs/yield/tuned_rq1_yield.csv

Per run it computes, overall and per stage: RRMSE, pooled R2, the persistence RRMSE and
the skill ``1 - RMSE / RMSE_persistence``. The tables then give, per backbone x cell, the
mean and sd over seeds and held-out sites, and the RQ1 contrasts (random - naive,
cgo - shuffled, cgo - random) paired by seed and site. Backbones are grouped by how they
handle the prior (cross-channel, channel-independent, absorbable), as in the RQ1 reading.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grid import LOG_ROOT, PRESETS, REFERENCE, Job, plan  # noqa: E402

TARGET = "mcFruitHar"
LOOKBACK_STEPS = 168  # hourly; the horizon starts this many steps after the window start
STEPS_PER_DAY = 24
# Crop stages by days since planting at the start of the horizon (docs/yield-task.md).
STAGES: tuple[tuple[str, float, float], ...] = (
    ("establishment", 0, 60),
    ("production", 60, 240),
    ("late season", 240, math.inf),
)
# The RQ1 reading: which backbones can use what the prior says.
HANDLING: dict[str, str] = {
    "itransformer": "A cross-channel",
    "timexer": "A cross-channel",
    "patchtst": "B channel-independent",
    "dlinear": "B channel-independent",
    "gru": "C absorbable",
    "linear": "C absorbable",
}
CELL_LABEL = {
    ("naive", "none"): "naive",
    ("random", REFERENCE): "random",
    ("shuffled", REFERENCE): "shuffled",
    ("cgo", REFERENCE): "CGO-RDF2Vec",
    ("cgo", "owl2vec-base"): "CGO-OWL2Vec*",
    ("cgo", "both-concat"): "CGO-both",
}
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("identity: random - naive", "random", "naive"),
    ("content: CGO-RDF2Vec - shuffled", "CGO-RDF2Vec", "shuffled"),
    ("CGO-RDF2Vec - random", "CGO-RDF2Vec", "random"),
)


def stage_of(start: pd.Series) -> pd.Series:
    """The crop stage of each window, from the day its horizon starts."""
    day = (start + LOOKBACK_STEPS) / STEPS_PER_DAY
    out = pd.Series("late season", index=start.index)
    for name, lo, hi in STAGES:
        out[(day >= lo) & (day < hi)] = name
    return out


def scores(w: pd.DataFrame) -> dict[str, float]:
    """RRMSE, pooled R2, persistence RRMSE and skill of one set of windows."""
    truth, pred, pers = w[f"truth_{TARGET}"], w[f"pred_{TARGET}"], w[f"persistence_{TARGET}"]
    if len(w) < 2:
        return dict.fromkeys(("rrmse", "r2", "rrmse_persistence", "skill", "n"), math.nan)
    rmse = float(((pred - truth) ** 2).mean() ** 0.5)
    rmse_p = float(((pers - truth) ** 2).mean() ** 0.5)
    denom = float(truth.abs().mean())
    ss_tot = float(((truth - truth.mean()) ** 2).sum())
    return {
        "rrmse": 100 * rmse / denom if denom else math.nan,
        "r2": 1 - float(((pred - truth) ** 2).sum()) / ss_tot if ss_tot else math.nan,
        "rrmse_persistence": 100 * rmse_p / denom if denom else math.nan,
        "skill": 1 - rmse / rmse_p if rmse_p else math.nan,
        "n": float(len(w)),
    }


def run_rows(job: Job, prefix: str, log_root: Path = LOG_ROOT) -> list[dict]:
    """The overall and per-stage scores of one finished run, or [] if it has no dump."""
    path = job.run_dir(prefix, log_root) / "test_windows.csv"
    if not path.is_file():
        return []
    w = pd.read_csv(path)
    w["stage"] = stage_of(w["start"])
    base = {
        "model": job.model,
        "handling": HANDLING.get(job.model, "?"),
        "cell": CELL_LABEL.get((job.arm, job.variant), f"{job.arm}/{job.variant}"),
        "holdout": job.holdout,
        "seed": job.seed,
    }
    rows = [{**base, "stage": "all", **scores(w)}]
    for name, _, _ in STAGES:
        rows.append({**base, "stage": name, **scores(w[w.stage == name])})
    return rows


def collect(prefix: str, log_root: Path = LOG_ROOT) -> pd.DataFrame:
    jobs = plan(**PRESETS[prefix]) if prefix in PRESETS else []
    rows = [r for j in jobs for r in run_rows(j, prefix, log_root)]
    return pd.DataFrame(rows)


def _fmt(v: float) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def summary(df: pd.DataFrame, stage: str = "all") -> pd.DataFrame:
    """Mean and sd over seeds and sites per backbone x cell, one stage."""
    d = df[df.stage == stage]
    g = d.groupby(["handling", "model", "cell"], sort=True)
    out = g.agg(
        n=("seed", "size"),
        rrmse=("rrmse", "mean"),
        rrmse_sd=("rrmse", "std"),
        r2=("r2", "mean"),
        rrmse_persistence=("rrmse_persistence", "mean"),
        skill=("skill", "mean"),
        skill_sd=("skill", "std"),
    )
    return out.reset_index()


def contrasts(df: pd.DataFrame, stage: str = "all") -> pd.DataFrame:
    """RQ1's contrasts paired by (holdout, seed), in % of the naive RRMSE, with a 95 % CI."""
    from scipy import stats

    d = df[df.stage == stage]
    rows = []
    for model, g in d.groupby("model", sort=True):
        wide = g.pivot_table(index=["holdout", "seed"], columns="cell", values="rrmse")
        naive = float(wide["naive"].mean()) if "naive" in wide else math.nan
        for name, a, b in CONTRASTS:
            if a not in wide or b not in wide:
                continue
            diff = (wide[a] - wide[b]).dropna()
            n = len(diff)
            if n < 2:
                continue
            half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / math.sqrt(n)
            p_t = stats.ttest_rel(wide.loc[diff.index, a], wide.loc[diff.index, b]).pvalue
            rows.append(
                {
                    "handling": HANDLING.get(model, "?"),
                    "model": model,
                    "contrast": name,
                    "n_pairs": n,
                    "mean_diff": float(diff.mean()),
                    "pct_of_naive": 100 * float(diff.mean()) / naive if naive else math.nan,
                    "ci95": float(half),
                    "p_t": float(p_t),
                }
            )
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    lines = [
        f"Yield, by held-out site: {df.holdout.nunique()} sites, {df.seed.nunique()} seeds, "
        f"{len(df[df.stage == 'all'])} runs. RRMSE in % of the mean harvest rate; skill = "
        "1 - RMSE / RMSE_persistence (persistence = last week's mean). Backbones grouped by how "
        "they handle the prior: A can use its content, B its identity only, C absorbs it.",
        "",
    ]
    for stage in ("all", *[s for s, _, _ in STAGES]):
        s = summary(df, stage)
        if s.empty:
            continue
        lines += [
            f"## {stage}",
            "",
            "| group | model | cell | n | RRMSE | sd | R2 | persistence RRMSE | skill | sd |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in s.iterrows():
            lines.append(
                f"| {r.handling} | {r.model} | {r.cell} | {int(r.n)} | {_fmt(r.rrmse)} | {_fmt(r.rrmse_sd)} "
                f"| {_fmt(r.r2)} | {_fmt(r.rrmse_persistence)} | {_fmt(r.skill)} | {_fmt(r.skill_sd)} |"
            )
        lines.append("")
    c = contrasts(df)
    if not c.empty:
        lines += [
            "## contrasts (all stages, paired by held-out site and seed; negative = first cell better)",
            "",
            "| group | model | contrast | pairs | mean diff | % of naive | CI95 ± | p_t |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in c.iterrows():
            lines.append(
                f"| {r.handling} | {r.model} | {r.contrast} | {int(r.n_pairs)} | {r.mean_diff:+.3f} "
                f"| {r.pct_of_naive:+.1f} % | {r.ci95:.3f} | {r.p_t:.3f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--prefix", default="tuned_rq1_yield", help="a yield preset / log prefix")
    p.add_argument("--log-root", type=Path, default=LOG_ROOT)
    p.add_argument("--markdown", type=Path, default=None)
    p.add_argument("--csv", type=Path, default=None, help="the per-run, per-stage scores")
    args = p.parse_args(argv)
    df = collect(args.prefix, args.log_root)
    if df.empty:
        print(f"no test_windows.csv under {args.log_root / args.prefix}", file=sys.stderr)
        return 1
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
    text = report(df)
    print(text)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
