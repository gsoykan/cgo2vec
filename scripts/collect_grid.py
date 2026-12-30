"""Collect the downstream grid: one collector for forecasting, yield and imputation.

Reads every completed run under ``logs/grid/<prefix>/`` (the layout ``grid.Job.run_dir``
writes), and builds, per task:

- ``runs.csv``         one row per run: the grid coordinates plus the metrics;
- ``summary.csv``      per (task, model, arm, variant, metric): n, mean, std, median, IQR
                       over (seed x holdout);
- ``contrasts.csv``    paired contrasts, joined on (task, model, seed, holdout): naive->cgo,
                       random->cgo, shuffled->cgo, naive->random, and the Stage B ablation pairs;
                       mean/median delta, win rate, and a Wilcoxon signed-rank p when scipy
                       is available (a sign test otherwise);
- ``per_holdout.csv``  the leave-one-location-out table: mean over seeds per held-out site;
- ``missing_jobs.txt`` cells an emitted ``jobs.json`` expected but that have no completed
                       run, in ``run_grid.py --from`` format, so they can be resubmitted;
- ``summary.md``       the headline tables, readable.

    uv run python scripts/collect_grid.py --prefix dg3
    uv run python scripts/collect_grid.py --prefix dg3 --expected jobs/dg3-main.json --min-epochs 5

A negative delta is an improvement for every metric but ``r2``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys
from contextlib import suppress
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid import (
    ABLATIONS,
    ALL_VARIANT_KEYS,
    ARMS,
    LOG_ROOT,
    NO_VARIANT,
    REFERENCE,
    ROOT,
    TASKS,
    Job,
    completed_metrics,
    parse_limit_tag,
)

SCORED = ["co2Air", "iGlob", "tAir", "tGroPipe", "tPipe", "tSky", "vpAir", "vpOut", "wind"]

# Metric columns per task, headline first. RRMSE (RMSE over the mean target, %) is the
# headline for the regression tasks and R2 the companion; ``test/loss`` is the normalised
# MSE. R2 is logged on the normalised scale (``test/r2/<name>``), which equals the physical
# one because the normalisation is affine.
FORECAST_TARGETS = ["tAir", "vpAir", "co2Air"]
METRICS: dict[str, list[str]] = {
    "forecast": [
        *[f"test/phys/rrmse_{t}" for t in FORECAST_TARGETS],
        *[f"test/r2/{t}" for t in FORECAST_TARGETS],
        *[f"test/phys/rmse_{t}" for t in FORECAST_TARGETS],
        "test/loss",
    ],
    "yield": [
        "test/phys/rrmse_mcFruitHar",
        "test/phys/r2_mcFruitHar",  # pooled over the split (the per-batch test/r2 is an artefact)
        "test/phys/rrmse_persistence_mcFruitHar",  # last week's mean, the baseline to beat
        "test/phys/skill_mcFruitHar",  # 1 - RMSE / RMSE_persistence
        "test/phys/rmse_mcFruitHar",
        "test/loss",
    ],
    "imputation": [
        "test/phys/nrmse_scored_mean",
        "test/phys/r2_scored_mean",
        "test/rmse/mean",
        "test/loss",
        *[f"test/phys/rmse_{c}" for c in SCORED],
    ],
}
DIAG = ["train/gate_alpha", "train/prior_rms", "epoch"]

# (name, baseline (arm, variant), aware (arm, variant)); delta = aware - baseline.
CONTRASTS: list[tuple[str, tuple[str, str], tuple[str, str]]] = [
    ("naive -> cgo", ("naive", NO_VARIANT), ("cgo", REFERENCE)),
    ("random -> cgo", ("random", REFERENCE), ("cgo", REFERENCE)),
    ("shuffled -> cgo", ("shuffled", REFERENCE), ("cgo", REFERENCE)),
    ("naive -> random", ("naive", NO_VARIANT), ("random", REFERENCE)),
    ("naive -> shuffled", ("naive", NO_VARIANT), ("shuffled", REFERENCE)),
    # the embedding-method comparison (RQ1): each method against the content-free
    # references, the methods against each other, and the concatenation against each
    ("naive -> cgo/owl2vec", ("naive", NO_VARIANT), ("cgo", "owl2vec-base")),
    ("random -> cgo/owl2vec", ("random", REFERENCE), ("cgo", "owl2vec-base")),
    ("shuffled -> cgo/owl2vec", ("shuffled", REFERENCE), ("cgo", "owl2vec-base")),
    ("shuffled -> cgo/both", ("shuffled", REFERENCE), ("cgo", "both-concat")),
    ("rdf2vec -> owl2vec", ("cgo", REFERENCE), ("cgo", "owl2vec-base")),
    ("rdf2vec -> both", ("cgo", REFERENCE), ("cgo", "both-concat")),
    ("owl2vec -> both", ("cgo", "owl2vec-base"), ("cgo", "both-concat")),
] + [
    (f"{name}: {a} vs {b}", ("cgo", b), ("cgo", a)) for name, pairs in ABLATIONS for a, b in pairs
]

# ``train_limit`` is carried as its name tag (``full`` / ``tl0.1``), never as a float, so it
# groups and joins cleanly (a None would become NaN and fall out of pandas group keys).
KEYS = ["task", "model", "arm", "variant", "holdout", "sites", "train_limit", "seed"]
CELL = ["task", "model", "arm", "variant", "sites", "train_limit"]


def _higher_is_better(metric: str) -> bool:
    return "/r2" in metric


# ── reading ───────────────────────────────────────────────────────────────────────────
def read_run(run_dir: Path, min_epochs: int = 0) -> dict[str, float] | None:
    """Last logged value of every metric/diagnostic column of a completed run, or None."""
    path = completed_metrics(run_dir)
    if path is None:
        return None
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, float] = {}
    for col in rows[0].keys() if rows else []:
        vals = [r[col] for r in rows if r.get(col) not in (None, "")]
        if vals:
            with suppress(ValueError):
                out[col] = float(vals[-1])
    epochs = out.get("epoch")
    if epochs is not None and epochs + 1 < min_epochs:
        return None
    out["run_dir"] = str(run_dir)  # type: ignore[assignment]
    return out


def scan(prefix: str, log_root: Path = LOG_ROOT, min_epochs: int = 0) -> pd.DataFrame:
    """Every completed run under the prefix as a long DataFrame."""
    pattern = os.path.join(str(log_root / prefix), *(["*"] * 7), "s*")
    records = []
    for d in sorted(glob.glob(pattern)):
        parts = Path(d).parts
        task, model, arm, variant, holdout, sites, limit, seed = parts[-8:]
        if task not in TASKS or not seed.startswith("s"):
            continue
        try:
            job = Job(
                task, model, arm, variant, holdout, int(seed[1:]), sites, parse_limit_tag(limit)
            )
        except ValueError:
            continue
        m = read_run(Path(d), min_epochs)
        if m is None:
            continue
        rec = job.to_dict()
        rec["train_limit"] = job.limit_tag
        rec.update(
            {k: v for k, v in m.items() if k in METRICS[task] or k in DIAG or k == "run_dir"}
        )
        records.append(rec)
    cols = KEYS + sorted({k for r in records for k in r} - set(KEYS))
    return pd.DataFrame.from_records(records, columns=cols)


# ── aggregation ───────────────────────────────────────────────────────────────────────
def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (task, model, arm, variant, metric): n, mean, std, median, q25, q75."""
    rows = []
    for (task, model, arm, variant, sites, limit), g in df.groupby(CELL, sort=False):
        for metric in METRICS[task] + DIAG:
            if metric not in g or g[metric].isna().all():
                continue
            v = g[metric].dropna()
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "arm": arm,
                    "variant": variant,
                    "sites": sites,
                    "train_limit": limit,
                    "metric": metric,
                    "n": len(v),
                    "mean": v.mean(),
                    "std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                    "median": v.median(),
                    "q25": v.quantile(0.25),
                    "q75": v.quantile(0.75),
                    "n_seeds": g["seed"].nunique(),
                    "n_holdouts": g["holdout"].nunique(),
                }
            )
    return pd.DataFrame(rows)


def _wilcoxon_p(deltas: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p (scipy), else an exact sign-test p."""
    d = [x for x in deltas if x != 0 and not math.isnan(x)]
    if len(d) < 2:
        return float("nan")
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(d).pvalue)
    except Exception:
        n, k = len(d), sum(1 for x in d if x < 0)
        tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
        return min(1.0, 2 * tail)


def paired(
    df: pd.DataFrame, base: tuple[str, str], aware: tuple[str, str], name: str
) -> pd.DataFrame:
    """One contrast: inner-join base and aware cells on (task, model, seed, holdout)."""
    a = df[(df.arm == base[0]) & (df.variant == base[1])]
    b = df[(df.arm == aware[0]) & (df.variant == aware[1])]
    if a.empty or b.empty:
        return pd.DataFrame()
    on = ["task", "model", "seed", "holdout", "sites", "train_limit"]
    j = a.merge(b, on=on, suffixes=("_base", "_aware"))
    rows = []
    for (task, model, sites, limit), g in j.groupby(
        ["task", "model", "sites", "train_limit"], sort=False
    ):
        for metric in METRICS[task]:
            cb, ca = f"{metric}_base", f"{metric}_aware"
            if cb not in g or ca not in g:
                continue
            pair = g[[cb, ca]].dropna()
            if pair.empty:
                continue
            d = (pair[ca] - pair[cb]).tolist()
            better = [x > 0 for x in d] if _higher_is_better(metric) else [x < 0 for x in d]
            base_mean = pair[cb].mean()
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "sites": sites,
                    "train_limit": limit,
                    "contrast": name,
                    "metric": metric,
                    "n_pairs": len(d),
                    "base_mean": base_mean,
                    "aware_mean": pair[ca].mean(),
                    "delta_mean": st.mean(d),
                    "delta_median": st.median(d),
                    "delta_std": st.stdev(d) if len(d) > 1 else float("nan"),
                    "delta_rel": st.mean(d) / base_mean if base_mean else float("nan"),
                    "win_rate": sum(better) / len(d),
                    "p_wilcoxon": _wilcoxon_p(d),
                }
            )
    return pd.DataFrame(rows)


def contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Every contrast in ``CONTRASTS`` that has data."""
    parts = [paired(df, base, aware, name) for name, base, aware in CONTRASTS]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def per_holdout(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per held-out location: the LOCO table, headline metric only."""
    rows = []
    for (task, model, arm, variant, sites, limit, holdout), g in df.groupby(
        [*CELL, "holdout"], sort=False
    ):
        metric = TASKS[task].headline
        if metric not in g:
            continue
        v = g[metric].dropna()
        if v.empty:
            continue
        rows.append(
            {
                "task": task,
                "model": model,
                "arm": arm,
                "variant": variant,
                "sites": sites,
                "train_limit": limit,
                "holdout": holdout,
                "metric": metric,
                "n_seeds": len(v),
                "mean": v.mean(),
                "std": v.std(ddof=1) if len(v) > 1 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def completeness(df: pd.DataFrame, expected: list[Job]) -> tuple[pd.DataFrame, list[Job]]:
    """Expected vs found per cell, and the list of jobs with no completed run."""
    have = (
        {tuple(r[k] for k in KEYS) for r in df[KEYS].to_dict("records")} if not df.empty else set()
    )

    def key(j: Job) -> tuple:
        return (j.task, j.model, j.arm, j.variant, j.holdout, j.sites, j.limit_tag, j.seed)

    missing = [j for j in expected if key(j) not in have]
    cells: dict[tuple, dict[str, int]] = {}
    for j in expected:
        c = cells.setdefault(
            (j.task, j.model, j.arm, j.variant, j.sites, j.limit_tag), {"expected": 0, "found": 0}
        )
        c["expected"] += 1
        if key(j) in have:
            c["found"] += 1
    table = pd.DataFrame([dict(zip(CELL, k, strict=True), **v) for k, v in cells.items()])
    return table, missing


# ── report ────────────────────────────────────────────────────────────────────────────
def _fmt(v, nd=4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{nd}g}"


def markdown(summary: pd.DataFrame, con: pd.DataFrame, prefix: str) -> str:
    """Headline tables: per task, arm x model on the headline metric, then the contrasts."""
    out = [f"# grid `{prefix}`\n"]
    for task, t in TASKS.items():
        s = (
            summary[(summary.task == task) & (summary.metric == t.headline)]
            if not summary.empty
            else summary
        )
        if s.empty:
            continue
        out.append(f"## {task}: `{t.headline}` (mean +- std over seed x holdout, n)\n")
        groups = list(s.groupby(["sites", "train_limit"], sort=False))
        for (sites, limit), sg in groups:
            if len(groups) > 1:
                out.append(f"sites `{sites}`, train_limit `{limit}`\n")
            arms = [
                (a, v) for a, v in sg[["arm", "variant"]].drop_duplicates().itertuples(index=False)
            ]
            arms.sort(
                key=lambda av: (
                    ARMS.index(av[0]),
                    ALL_VARIANT_KEYS.index(av[1]) if av[1] in ALL_VARIANT_KEYS else -1,
                )
            )
            out.append(
                "| model | "
                + " | ".join(a if v == NO_VARIANT else f"{a}/{v}" for a, v in arms)
                + " |"
            )
            out.append("|---|" + "---|" * len(arms))
            for model in [m.key for m in t.models]:
                cells = []
                for a, v in arms:
                    r = sg[(sg.model == model) & (sg.arm == a) & (sg.variant == v)]
                    cells.append(
                        ""
                        if r.empty
                        else f"{_fmt(r['mean'].iloc[0])} +- {_fmt(r['std'].iloc[0], 2)} ({int(r['n'].iloc[0])})"
                    )
                if any(cells):
                    out.append(f"| {model} | " + " | ".join(cells) + " |")
            out.append("")
        c = con[(con.task == task) & (con.metric == t.headline)] if not con.empty else con
        if c.empty:
            continue
        out.append(
            f"### {task}: paired contrasts on `{t.headline}` (delta = aware - base; negative = better unless r2)\n"
        )
        out.append(
            "| model | sites | train_limit | contrast | n | base | delta mean | delta rel | win rate | p |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in c.itertuples(index=False):
            out.append(
                f"| {r.model} | {r.sites} | {r.train_limit} | {r.contrast} | {r.n_pairs} "
                f"| {_fmt(r.base_mean)} | {_fmt(r.delta_mean)} "
                f"| {_fmt(100 * r.delta_rel, 3)}% | {_fmt(r.win_rate, 2)} | {_fmt(r.p_wilcoxon, 2)} |"
            )
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--prefix", default="dg3")
    ap.add_argument("--log-root", default=str(LOG_ROOT))
    ap.add_argument("--out", help="output dir, default outputs/grid/<prefix>")
    ap.add_argument(
        "--min-epochs", type=int, default=0, help="drop runs that trained fewer epochs"
    )
    ap.add_argument(
        "--expected", help="jobs.json from run_grid.py --emit, for the completeness check"
    )
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "outputs" / "grid" / args.prefix
    out.mkdir(parents=True, exist_ok=True)
    df = scan(args.prefix, Path(args.log_root), args.min_epochs)
    print(f"{len(df)} completed runs under {Path(args.log_root) / args.prefix}")
    if df.empty:
        return 1
    df.to_csv(out / "runs.csv", index=False)

    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    con = contrasts(df)
    con.to_csv(out / "contrasts.csv", index=False)
    per_holdout(df).to_csv(out / "per_holdout.csv", index=False)

    if args.expected:
        meta = json.loads(Path(args.expected).read_text(encoding="utf-8"))
        expected = [Job(**j) for j in meta["jobs"]]
        table, missing = completeness(df, expected)
        table.to_csv(out / "completeness.csv", index=False)
        with open(out / "missing_jobs.txt", "w", encoding="utf-8", newline="\n") as fh:
            for j in missing:
                fh.write(
                    j.task_name(meta["prefix"])
                    + "\t"
                    + " ".join(j.overrides(meta["prefix"], meta.get("smoke", False)))
                    + "\n"
                )
        print(
            f"completeness: {len(expected) - len(missing)}/{len(expected)} expected runs found; "
            f"{len(missing)} listed in {out / 'missing_jobs.txt'}"
        )

    md = markdown(summary, con, args.prefix)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
