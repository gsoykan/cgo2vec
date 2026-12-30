"""Tables, figures and CSVs of the tuned RQ presets.

Reads the collected per-run files ``outputs/grid/tuned_*/runs.csv`` and the yield stage
file ``outputs/grid/tuned_rq1_yield/yield_stages.csv`` and writes

- ``docs/results/rq-<date>/*.csv``: every run (``runs_all.csv``), the cell means of each
  preset with their sd and 95 % interval, the paired contrasts, the yield skill per site
  and per crop stage;
- ``docs/figures/rq/*.png``: the cell means of RQ1 (forecast, imputation), the three RQ1
  contrasts per task and backbone, RQ2 per held-out site, RQ3 against the history, the
  yield skill per cell and per site;
- ``docs/rq-results-<date>.md``: the tables as markdown.

    uv run python scripts/rq_results.py [--date 2026-10-23]

Cells: naive, random, shuffled, CGO-RDF2Vec, CGO-OWL2Vec*, CGO-both. Contrasts are paired
by seed (and held-out site where there is one): identity = random - naive, content =
CGO-RDF2Vec - shuffled, and CGO-RDF2Vec - random; negative = the first cell better, in %
of the second cell's mean, with a 95 % t interval, a paired t-test and a Wilcoxon test.
Forecast is reported per target (tAir, vpAir, co2Air) and combined: the cell tables carry
the mean of the three RRMSEs (``rrmse_mean``), the contrasts the mean of the three
per-target relative changes of each pair (``metric = mean of 3``).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "outputs" / "grid"

CELL = {
    ("naive", "none"): "naive",
    ("random", "imports-base"): "random",
    ("shuffled", "imports-base"): "shuffled",
    ("cgo", "imports-base"): "CGO-RDF2Vec",
    ("cgo", "owl2vec-base"): "CGO-OWL2Vec*",
    ("cgo", "both-concat"): "CGO-both",
}
CELLS = list(CELL.values())
HANDLING = {
    "itransformer": "A cross-channel",
    "timexer": "A cross-channel",
    "patchtst": "B channel-independent",
    "dlinear": "B channel-independent",
    "gru": "C absorbable",
    "linear": "C absorbable",
}
MODELS = list(HANDLING)  # the reading order: A, B, C
LABEL = {
    "itransformer": "iTransformer",
    "timexer": "TimeXer",
    "patchtst": "PatchTST",
    "dlinear": "DLinear",
    "gru": "GRU",
    "linear": "Linear",
}
CONTRASTS = [  # (name, cell a, cell b): a - b
    ("identity: random - naive", "random", "naive"),
    ("content: CGO-RDF2Vec - shuffled", "CGO-RDF2Vec", "shuffled"),
    ("CGO-RDF2Vec - random", "CGO-RDF2Vec", "random"),
    ("content: CGO-OWL2Vec* - shuffled", "CGO-OWL2Vec*", "shuffled"),
    ("content: CGO-both - shuffled", "CGO-both", "shuffled"),
]
METRIC = {
    "forecast": "test/phys/rrmse_tAir",
    "imputation": "test/phys/nrmse_scored_mean",
    "yield": "test/phys/rrmse_mcFruitHar",
}
METRIC_LABEL = {
    "forecast": "RRMSE of tAir, %",
    "imputation": "scored NRMSE",
    "yield": "RRMSE of the weekly harvest, %",
}
HISTORY = {"full": 100, "tl0.02": 2, "tl0.05": 5, "tl0.1": 10, "tl0.33": 33}
TARGETS = ["tAir", "vpAir", "co2Air"]
FORECAST_METRICS = {t: f"test/phys/rrmse_{t}" for t in TARGETS} | {"mean": "rrmse_mean"}

# The validated six-slot categorical palette, in order (dataviz reference palette).
COLOR = dict(zip(CELLS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"], strict=True))
SURFACE, TEXT, TEXT_2, GRID_C = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID_C,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


# ── data ───────────────────────────────────────────────────────────────────────────────


def load(prefix: str) -> pd.DataFrame:
    d = pd.read_csv(GRID / prefix / "runs.csv")
    d["preset"] = prefix
    d["cell"] = [CELL.get((a, v), f"{a}/{v}") for a, v in zip(d.arm, d.variant, strict=True)]
    d["handling"] = d.model.map(HANDLING)
    d["history_pct"] = d.train_limit.map(HISTORY)
    if d.task.iloc[0] == "forecast":
        d["rrmse_mean"] = d[[f"test/phys/rrmse_{t}" for t in TARGETS]].mean(axis=1)
    return d


def cells(d: pd.DataFrame, metric: str, keys: list[str]) -> pd.DataFrame:
    g = d.groupby([*keys, "cell"], sort=False)[metric]
    out = g.agg(n="size", mean="mean", sd="std").reset_index()
    out["ci95"] = stats.t.ppf(0.975, out.n - 1) * out.sd / np.sqrt(out.n)
    out["cell"] = pd.Categorical(out.cell, CELLS, ordered=True)
    return out.sort_values([*keys, "cell"]).reset_index(drop=True)


def _paired(rel: pd.Series, diff: pd.Series | None, base: float, label: str) -> dict:
    """Summary of one contrast from its per-pair relative changes (in %)."""
    n = len(rel)
    half = stats.t.ppf(0.975, n - 1) * rel.std(ddof=1) / math.sqrt(n)
    p_t = float(stats.ttest_1samp(rel, 0).pvalue)
    try:
        p_w = float(stats.wilcoxon(rel).pvalue)
    except ValueError:
        p_w = math.nan
    return {
        "metric": label,
        "n_pairs": n,
        "base_mean": base,
        "mean_diff": float(diff.mean()) if diff is not None else math.nan,
        "pct_of_base": float(rel.mean()),
        "ci95_pct": float(half),
        "p_t": p_t,
        "p_wilcoxon": p_w,
        "wins": int((rel < 0).sum()),
    }


def contrasts(d: pd.DataFrame, metrics: dict[str, str] | str, keys: list[str], pair_by: list[str]) -> pd.DataFrame:
    """Paired contrasts per group of ``keys``, pairs over ``pair_by`` (seed, holdout).

    ``metrics`` maps a label to a run column. With several, each gets its rows and a
    ``mean of 3`` row averages the per-target relative changes of every pair first, so
    the three targets weigh the same whatever their scale.
    """
    if isinstance(metrics, str):
        metrics = {"": metrics}
    per_target = {k: v for k, v in metrics.items() if k != "mean"}
    rows = []
    for key, g in d.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        wides = {k: g.pivot_table(index=pair_by, columns="cell", values=v) for k, v in per_target.items()}
        for name, a, b in CONTRASTS:
            rels = {}
            for k, wide in wides.items():
                if a not in wide or b not in wide:
                    continue
                pair = wide[[a, b]].dropna()
                if len(pair) < 2:
                    continue
                rel = 100 * (pair[a] - pair[b]) / pair[b]
                rels[k] = rel
                rows.append({**dict(zip(keys, key, strict=True)), "contrast": name, **_paired(rel, pair[a] - pair[b], float(pair[b].mean()), k)})
            if len(rels) > 1:
                rel = pd.concat(rels.values(), axis=1).mean(axis=1)
                rows.append({**dict(zip(keys, key, strict=True)), "contrast": name, **_paired(rel, None, math.nan, "mean of 3")})
    return pd.DataFrame(rows)


# ── figures ────────────────────────────────────────────────────────────────────────────


def _legend(ax, cells_=CELLS, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in cells_]
    ax.legend(handles, cells_, ncol=min(6, len(cells_)), fontsize=8, **kw)


def grouped_bars(ax, table: pd.DataFrame, groups: list[str], group_col: str, cells_: list[str], ylabel: str, labels=None):
    width = 0.8 / len(cells_)
    for j, c in enumerate(cells_):
        sub = table[table.cell == c].set_index(group_col).reindex(groups)
        x = np.arange(len(groups)) + (j - (len(cells_) - 1) / 2) * width
        ax.bar(x, sub["mean"], width * 0.92, color=COLOR[c], yerr=sub["sd"], error_kw={"elinewidth": 0.8, "ecolor": TEXT_2, "capsize": 0})
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(labels or groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID_C, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_cells(table: pd.DataFrame, models: list[str], ylabel: str, title: str, path: Path, ylim=None, cells_=None):
    cells_ = cells_ or CELLS
    fig, ax = plt.subplots(figsize=(1.5 + 1.4 * len(models), 3.6))
    grouped_bars(ax, table, models, "model", cells_, ylabel, labels=[LABEL[m] for m in models])
    if ylim:
        ax.set_ylim(*ylim)
    else:
        lo = float(table["mean"].min())
        hi = float((table["mean"] + table["sd"].fillna(0)).max())
        ax.set_ylim(max(0, lo - 0.25 * (hi - lo)), hi + 0.15 * (hi - lo))
    # the handling classes as brackets under the groups
    pos = {m: i for i, m in enumerate(models)}
    for cls in dict.fromkeys(HANDLING[m] for m in models):
        idx = [pos[m] for m in models if HANDLING[m] == cls]
        ax.annotate(cls, ((min(idx) + max(idx)) / 2, -0.17), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color=TEXT_2)
    ax.set_title(title, loc="left")
    _legend(ax, cells_, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_targets(fc: pd.DataFrame, models: list[str], title: str, path: Path):
    """Four panels: the three targets and their mean, cells per backbone."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (t, label) in zip(axes.flat, [("tAir", "tAir"), ("vpAir", "vpAir"), ("co2Air", "co2Air"), ("mean", "mean of the three")], strict=True):
        tab = fc.rename(columns={f"rrmse_{t}": "mean", f"rrmse_{t}_ci95": "sd"})
        grouped_bars(ax, tab, models, "model", CELLS, "RRMSE, %", labels=[LABEL[m] for m in models])
        lo = float(tab["mean"].min())
        hi = float((tab["mean"] + tab["sd"].fillna(0)).max())
        ax.set_ylim(max(0, lo - 0.25 * (hi - lo)), hi + 0.15 * (hi - lo))
        ax.set_title(label, loc="left")
        ax.tick_params(labelbottom=True)
    _legend(axes[1, 0], loc="upper center", bbox_to_anchor=(1.05, -0.18))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_contrasts(con: dict[str, pd.DataFrame], path: Path):
    """Three panels (forecast, imputation, yield): the three main contrasts per backbone."""
    names = [c[0] for c in CONTRASTS[:3]]
    colors = {names[0]: COLOR["random"], names[1]: COLOR["CGO-RDF2Vec"], names[2]: "#6250d6"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (task, d) in zip(axes, con.items(), strict=True):
        models = [m for m in MODELS if m in set(d.model)]
        for i, m in enumerate(models):
            for k, name in enumerate(names):
                r = d[(d.model == m) & (d.contrast == name)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = len(models) - 1 - i + (1 - k) * 0.22
                ax.errorbar(r.pct_of_base, y, xerr=r.ci95_pct, fmt="o", ms=4.5, color=colors[name], ecolor=colors[name], elinewidth=1.2, capsize=2)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([LABEL[m] for m in reversed(models)])
        ax.set_title(task, loc="left")
        ax.grid(axis="x", color=GRID_C, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("% of the reference cell's error (negative = the first cell better)")
    handles = [plt.Line2D([], [], marker="o", color=colors[n], linestyle="") for n in names]
    fig.legend(handles, names, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=8)
    fig.suptitle("RQ1: identity and content effects, 95 % interval over seeds (and held-out sites for yield)", x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_rq2(table: pd.DataFrame, path: Path):
    sites = ["ams", "kir", "uru", "sha", "ven"]
    cells_ = [c for c in CELLS if c in set(table.cell)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, m in zip(axes, ["itransformer", "timexer"], strict=True):
        grouped_bars(ax, table[table.model == m], sites, "holdout", cells_, "RRMSE of tAir on the held-out site, %")
        ax.set_title(f"RQ2 transfer, {LABEL[m]}: mean and 95 % interval over 5 seeds", loc="left")
        ax.set_ylim(4, 8)
    _legend(axes[0], cells_, loc="upper center", bbox_to_anchor=(1.05, -0.12))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_rq3(table: pd.DataFrame, path: Path, ylabel: str = "RRMSE of tAir, %"):
    cells_ = [c for c in CELLS if c in set(table.cell)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, m in zip(axes, ["itransformer", "timexer"], strict=True):
        for c in cells_:
            s = table[(table.model == m) & (table.cell == c)].sort_values("history_pct")
            ax.errorbar(s.history_pct, s["mean"], yerr=s["sd"], color=COLOR[c], marker="o", ms=4, linewidth=1.8, capsize=0, label=c)
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 33, 100])
        ax.set_xticklabels(["2 %", "5 %", "10 %", "33 %", "100 %"])
        ax.set_xlabel("training history kept (most recent)")
        ax.set_title(f"RQ3 scarcity, {LABEL[m]}: mean and 95 % interval over 5 seeds", loc="left")
        ax.grid(color=GRID_C, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.2))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_yield_skill(table: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    grouped_bars(ax, table, MODELS, "model", CELLS, "skill over persistence (1 - RMSE / RMSE_persistence)", labels=[LABEL[m] for m in MODELS])
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_title("RQ1 yield: skill per backbone and cell, mean and 95 % interval over 4 held-out sites x 5 seeds", loc="left")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_yield_sites(sites: pd.DataFrame, path: Path):
    """Skill of the naive and the CGO-RDF2Vec cell per backbone and held-out site."""
    holdouts = ["ams", "kir", "cal", "sam"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, c in zip(axes, ["naive", "CGO-RDF2Vec"], strict=True):
        m = sites[sites.cell == c].pivot(index="model", columns="holdout", values="skill").reindex(MODELS)[holdouts]
        v = m.to_numpy(dtype=float)
        ax.imshow(v, cmap="RdBu", vmin=-0.6, vmax=0.6, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=TEXT if abs(v[i, j]) < 0.4 else SURFACE)
        ax.set_xticks(range(len(holdouts)))
        ax.set_xticklabels(holdouts)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([LABEL[m] for m in MODELS])
        ax.set_title(f"skill, {c} cell", loc="left")
        ax.spines[:].set_visible(False)
    fig.suptitle("RQ1 yield by held-out site: mean skill over 5 seeds (blue above persistence, red below)", x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ── markdown ───────────────────────────────────────────────────────────────────────────


def md_cells(table: pd.DataFrame, key: str, digits: int = 2) -> str:
    cells_ = [c for c in CELLS if c in set(table.cell)]
    lines = ["| " + key + " | " + " | ".join(cells_) + " |", "|---" * (len(cells_) + 1) + "|"]
    for k in table[key].unique():
        row = [str(k)]
        for c in cells_:
            r = table[(table[key] == k) & (table.cell == c)]
            row.append("—" if r.empty else f"{r['mean'].iloc[0]:.{digits}f} ± {r['sd'].iloc[0]:.{digits}f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def md_forecast_cells(table: pd.DataFrame, key: str) -> str:
    """Rows = key x target (the three and their mean), columns = cells, mean ± CI95."""
    cells_ = [c for c in CELLS if c in set(table.cell)]
    lines = ["| " + key + " | target | " + " | ".join(cells_) + " |", "|---" * (len(cells_) + 2) + "|"]
    for k in table[key].unique():
        for t, label in [("tAir", "tAir"), ("vpAir", "vpAir"), ("co2Air", "co2Air"), ("mean", "mean of 3")]:
            row = [str(k), label]
            for c in cells_:
                r = table[(table[key] == k) & (table.cell == c)]
                row.append("—" if r.empty else f"{r[f'rrmse_{t}'].iloc[0]:.2f} ± {r[f'rrmse_{t}_ci95'].iloc[0]:.2f}")
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def md_contrasts_targets(d: pd.DataFrame, keys: list[str]) -> str:
    """Rows = keys x contrast, columns = the relative effect per target and their mean."""
    cols = ["tAir", "vpAir", "co2Air", "mean of 3"]
    head = [*keys, "contrast", "pairs", *[f"{c} (% ± CI95)" for c in cols], "p (t), mean of 3", "wins, mean of 3"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for grp, g in d.groupby([*keys, "contrast"], sort=False):
        grp = grp if isinstance(grp, tuple) else (grp,)
        row = [str(x) for x in grp]
        m = g.set_index("metric")
        row.append(str(int(m.n_pairs.iloc[0])))
        for c in cols:
            row.append(f"{m.loc[c, 'pct_of_base']:+.1f} ± {m.loc[c, 'ci95_pct']:.1f}" if c in m.index else "—")
        row.append(f"{m.loc['mean of 3', 'p_t']:.3f}" if "mean of 3" in m.index else "—")
        row.append(f"{int(m.loc['mean of 3', 'wins'])}/{int(m.loc['mean of 3', 'n_pairs'])}" if "mean of 3" in m.index else "—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def md_contrasts(d: pd.DataFrame, keys: list[str]) -> str:
    head = [*keys, "contrast", "pairs", "% of reference", "CI95 ±", "p (t)", "p (Wilcoxon)", "wins"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for _, r in d.iterrows():
        lines.append(
            "| " + " | ".join(str(r[k]) for k in keys)
            + f" | {r.contrast} | {int(r.n_pairs)} | {r.pct_of_base:+.1f} | {r.ci95_pct:.1f} | {r.p_t:.3f} | "
            + ("—" if pd.isna(r.p_wilcoxon) else f"{r.p_wilcoxon:.3f}") + f" | {int(r.wins)}/{int(r.n_pairs)} |"
        )
    return "\n".join(lines)


# ── main ───────────────────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2026-10-23")
    args = ap.parse_args(argv)
    out = ROOT / "docs" / "results" / f"rq-{args.date}"
    fig_dir = ROOT / "docs" / "figures" / "rq"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rq1 = load("tuned_rq1")
    imp = load("tuned_rq1_imputation")
    rq2 = load("tuned_rq2")
    rq3 = load("tuned_rq3")
    yld = load("tuned_rq1_yield")
    stages = pd.read_csv(GRID / "tuned_rq1_yield" / "yield_stages.csv")

    # every run, the key columns first
    all_runs = pd.concat([rq1, imp, rq2, rq3, yld], ignore_index=True)
    first = ["preset", "task", "model", "handling", "cell", "arm", "variant", "holdout", "train_limit", "history_pct", "seed", "epoch"]
    all_runs = all_runs[first + [c for c in all_runs.columns if c not in first and c != "run_dir"]]
    all_runs.to_csv(out / "runs_all.csv", index=False)

    # RQ1 forecast: three targets
    def forecast_cells(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """Cell means of the three targets and of their mean, with sd and 95 % interval."""
        out = None
        for t, col in FORECAST_METRICS.items():
            c = cells(d, col, keys).rename(columns={"mean": f"rrmse_{t}", "sd": f"rrmse_{t}_sd", "ci95": f"rrmse_{t}_ci95"})
            out = c if out is None else out.merge(c, on=[*keys, "cell", "n"])
        return out

    fc = forecast_cells(rq1, ["model"])
    fc.insert(1, "handling", fc.model.map(HANDLING))
    fc["model"] = pd.Categorical(fc.model, MODELS, ordered=True)
    fc = fc.sort_values(["model", "cell"])
    fc.to_csv(out / "rq1_forecast_cells.csv", index=False)
    fc_t = fc.rename(columns={"rrmse_tAir": "mean", "rrmse_tAir_ci95": "sd"})  # the whisker and the ± are the 95 % interval
    con_fc = contrasts(rq1, FORECAST_METRICS, ["model"], ["seed"])

    # RQ1 imputation
    ic = cells(imp, METRIC["imputation"], ["model"]).rename(columns={"mean": "nrmse", "sd": "nrmse_sd", "ci95": "nrmse_ci95"})
    ic.insert(1, "handling", ic.model.map(HANDLING))
    ic.to_csv(out / "rq1_imputation_cells.csv", index=False)
    con_imp = contrasts(imp, {"nrmse": METRIC["imputation"]}, ["model"], ["seed"])

    # RQ2 per held-out site, and pooled over sites
    r2c = forecast_cells(rq2, ["model", "holdout"])
    r2c.to_csv(out / "rq2_cells.csv", index=False)
    r2p = forecast_cells(rq2, ["model"])
    r2p.insert(1, "handling", r2p.model.map(HANDLING))
    r2p.to_csv(out / "rq2_pooled.csv", index=False)
    con_rq2 = contrasts(rq2, FORECAST_METRICS, ["model"], ["holdout", "seed"])
    con_rq2_site = contrasts(rq2, FORECAST_METRICS, ["model", "holdout"], ["seed"])

    # RQ3 with the 100 % point from RQ1
    r3 = pd.concat([rq3, rq1[rq1.model.isin(["itransformer", "timexer"]) & rq1.cell.isin(set(rq3.cell))]], ignore_index=True)
    r3c = forecast_cells(r3, ["model", "history_pct"])
    r3c.to_csv(out / "rq3_cells.csv", index=False)
    con_rq3 = contrasts(r3, FORECAST_METRICS, ["model", "history_pct"], ["seed"])

    # yield: cells, per site, per stage
    yc = None
    for name, col in [("rrmse", "test/phys/rrmse_mcFruitHar"), ("skill", "test/phys/skill_mcFruitHar"), ("r2", "test/phys/r2_mcFruitHar"), ("persistence_rrmse", "test/phys/rrmse_persistence_mcFruitHar")]:
        c = cells(yld, col, ["model"]).rename(columns={"mean": name, "sd": f"{name}_sd", "ci95": f"{name}_ci95"})
        yc = c if yc is None else yc.merge(c, on=["model", "cell", "n"])
    yc.insert(1, "handling", yc.model.map(HANDLING))
    yc["model"] = pd.Categorical(yc.model, MODELS, ordered=True)
    yc = yc.sort_values(["model", "cell"])
    yc.to_csv(out / "yield_cells.csv", index=False)
    ys = yld.groupby(["model", "cell", "holdout"], sort=False).agg(n=("seed", "size"), rrmse=("test/phys/rrmse_mcFruitHar", "mean"), skill=("test/phys/skill_mcFruitHar", "mean"), persistence_rrmse=("test/phys/rrmse_persistence_mcFruitHar", "mean")).reset_index()
    ys.to_csv(out / "yield_sites.csv", index=False)
    st = stages.groupby(["model", "cell", "stage"], sort=False).agg(n=("seed", "size"), rrmse=("rrmse", "mean"), persistence_rrmse=("rrmse_persistence", "mean"), skill=("skill", "mean"), r2=("r2", "mean")).reset_index()
    st.to_csv(out / "yield_stages.csv", index=False)
    con_y = contrasts(yld, {"rrmse": METRIC["yield"]}, ["model"], ["holdout", "seed"])

    # all contrasts in one file
    allc = pd.concat(
        [
            con_fc.assign(preset="tuned_rq1", task="forecast", condition="15 sites pooled"),
            con_imp.assign(preset="tuned_rq1_imputation", task="imputation", condition="15 sites pooled"),
            con_rq2.assign(preset="tuned_rq2", task="forecast", condition="5 held-out sites pooled"),
            con_rq2_site.assign(preset="tuned_rq2", task="forecast", condition=lambda d: "held-out " + d.holdout).drop(columns="holdout"),
            con_rq3.assign(preset="tuned_rq3", task="forecast", condition=lambda d: d.history_pct.astype(int).astype(str) + " % history").drop(columns="history_pct"),
            con_y.assign(preset="tuned_rq1_yield", task="yield", condition="4 held-out sites pooled"),
        ],
        ignore_index=True,
    )
    allc.insert(1, "handling", allc.model.map(HANDLING))
    allc = allc[["preset", "task", "model", "handling", "condition", "contrast", "metric", "n_pairs", "base_mean", "mean_diff", "pct_of_base", "ci95_pct", "p_t", "p_wilcoxon", "wins"]]
    allc.to_csv(out / "contrasts.csv", index=False)

    # figures
    fig_cells(fc_t, MODELS, METRIC_LABEL["forecast"], "RQ1 forecast: test RRMSE of tAir per cell, mean and 95 % interval over 5 seeds, 15 sites pooled", fig_dir / "rq1_forecast_cells.png")
    fig_cells(ic.rename(columns={"nrmse": "mean", "nrmse_ci95": "sd"}), ["itransformer", "patchtst", "dlinear"], METRIC_LABEL["imputation"], "RQ1 imputation: scored NRMSE per cell, mean and 95 % interval over 5 seeds", fig_dir / "rq1_imputation_cells.png")
    fig_contrasts({"forecast (mean of 3 targets)": con_fc[con_fc.metric == "mean of 3"], "imputation": con_imp, "yield": con_y}, fig_dir / "rq1_contrasts.png")
    fig_targets(fc, MODELS, "RQ1 forecast per target and combined: test RRMSE, mean and 95 % interval over 5 seeds", fig_dir / "rq1_forecast_targets.png")
    fig_cells(r2p.rename(columns={"rrmse_mean": "mean", "rrmse_mean_ci95": "sd"}), ["itransformer", "timexer"], "mean RRMSE over tAir, vpAir, co2Air, %", "RQ2 pooled over 5 held-out sites, mean of the three targets: 95 % interval over 25 runs", fig_dir / "rq2_pooled_mean.png", cells_=[c for c in CELLS if c in set(r2p.cell)])
    fig_rq3(r3c.rename(columns={"rrmse_mean": "mean", "rrmse_mean_ci95": "sd"}), fig_dir / "rq3_history_mean.png", ylabel="mean RRMSE over tAir, vpAir, co2Air, %")
    fig_rq2(r2c.rename(columns={"rrmse_tAir": "mean", "rrmse_tAir_ci95": "sd"}), fig_dir / "rq2_sites.png")
    fig_cells(r2p.rename(columns={"rrmse_tAir": "mean", "rrmse_tAir_ci95": "sd"}), ["itransformer", "timexer"], "RRMSE of tAir on the held-out site, %", "RQ2 transfer pooled over 5 held-out sites: mean and 95 % interval over 25 runs (5 sites x 5 seeds)", fig_dir / "rq2_pooled.png", ylim=(4.5, 6.5), cells_=[c for c in CELLS if c in set(r2p.cell)])
    fig_rq3(r3c.rename(columns={"rrmse_tAir": "mean", "rrmse_tAir_ci95": "sd"}), fig_dir / "rq3_history.png")
    fig_yield_skill(yc.rename(columns={"skill": "mean", "skill_ci95": "sd"}), fig_dir / "yield_skill.png")
    fig_yield_sites(ys, fig_dir / "yield_sites.png")

    # markdown
    def sel(d, names=None):
        names = names or [c[0] for c in CONTRASTS[:3]]
        return d[d.contrast.isin(names)]

    md = [
        f"# RQ results, tuned presets ({args.date})",
        "",
        "Six cells per backbone (naive, random, shuffled, CGO-RDF2Vec, CGO-OWL2Vec*, CGO-both; every "
        "conditioned cell under the all-together prior design), the optimized protocol, five seeds. "
        "Run on a GPU cluster on 2026-10-23: 1 438 runs, none failed, about 110 GPU hours. "
        "CSVs in `docs/results/rq-" + args.date + "/`, figures in "
        "`docs/figures/rq/`. Every ± in the cell tables is a 95 % t interval of the mean over the "
        "seeds (over 4 held-out sites x 5 seeds for yield); the CSVs carry the sd as well. Contrasts "
        "are paired by seed (and held-out site where there is one): negative = the first cell "
        "better, in % of the second cell's mean, with a 95 % t interval.",
        "",
        "## RQ1 forecast: 15 sites pooled, chronological (`tuned_rq1`, 180 runs)",
        "",
        "Test RRMSE in % per target and the mean of the three, mean ± 95 % interval over 5 seeds. Backbones by "
        "prior handling: A iTransformer, TimeXer (cross-channel); B PatchTST, DLinear (identity only); C GRU, "
        "Linear (absorbable controls).",
        "",
        md_forecast_cells(fc.assign(model=fc.model.map(LABEL)), "model"),
        "",
        "![](figures/rq/rq1_forecast_targets.png)",
        "",
        "![](figures/rq/rq1_forecast_cells.png)",
        "",
        "Contrasts per target, and the mean of the three per-target relative changes of each pair:",
        "",
        md_contrasts_targets(sel(con_fc).assign(model=lambda d: d.model.map(LABEL)), ["model"]),
        "",
        "## RQ1 imputation: 20 % missing, 15 sites pooled (`tuned_rq1_imputation`, 90 runs)",
        "",
        "Scored NRMSE, mean ± 95 % interval over 5 seeds. Three backbones only: the repo has no "
        "TimeXer or GRU imputer and the Linear imputer has no conditioner, so imputation has no "
        "absorbable control row yet (open item, 2026-10-23).",
        "",
        md_cells(ic.rename(columns={"nrmse": "mean", "nrmse_ci95": "sd"}).assign(model=lambda d: d.model.map(LABEL)), "model", 3),
        "",
        "![](figures/rq/rq1_imputation_cells.png)",
        "",
        md_contrasts(sel(con_imp).assign(model=lambda d: d.model.map(LABEL)), ["model"]),
        "",
        "![](figures/rq/rq1_contrasts.png)",
        "",
        "## RQ2 transfer to an unseen site (`tuned_rq2`, 250 runs)",
        "",
        "Test RRMSE on the held-out site per target and combined, mean ± 95 % interval over 5 seeds.",
        "",
        md_forecast_cells(r2c.assign(key=lambda d: d.model.map(LABEL) + ", " + d.holdout), "key"),
        "",
        "![](figures/rq/rq2_sites.png)",
        "",
        "Pooled over the five held-out sites: mean ± 95 % interval over 25 runs (5 sites x 5 seeds).",
        "",
        md_forecast_cells(r2p.assign(model=lambda d: d.model.map(LABEL)), "model"),
        "",
        "![](figures/rq/rq2_pooled.png)",
        "",
        "![](figures/rq/rq2_pooled_mean.png)",
        "",
        "Contrasts pooled over the five sites (25 pairs, paired by site and seed):",
        "",
        md_contrasts_targets(sel(con_rq2).assign(model=lambda d: d.model.map(LABEL)), ["model"]),
        "",
        "## RQ3 data scarcity (`tuned_rq3`, 200 runs; the 100 % point is `tuned_rq1`)",
        "",
        "Test RRMSE per target and combined, 15 sites pooled, the most recent fraction of the training history kept.",
        "",
        md_forecast_cells(r3c.assign(key=lambda d: d.model.map(LABEL) + ", " + d.history_pct.astype(int).astype(str) + " %"), "key"),
        "",
        "![](figures/rq/rq3_history.png)",
        "",
        "![](figures/rq/rq3_history_mean.png)",
        "",
        md_contrasts_targets(sel(con_rq3).assign(model=lambda d: d.model.map(LABEL), history=lambda d: d.history_pct.astype(int).astype(str) + " %"), ["model", "history"]),
        "",
        "## RQ1 yield: 8 healthy sites, held out in turn (`tuned_rq1_yield`, 720 runs)",
        "",
        "RRMSE of the weekly harvest in %, skill over persistence (1 - RMSE / RMSE_persistence), mean ± "
        "95 % interval over 4 held-out sites x 5 seeds; persistence RRMSE " + f"{yc.persistence_rrmse.iloc[0]:.1f} %.",
        "",
        md_cells(yc.rename(columns={"rrmse": "mean", "rrmse_ci95": "sd"}).assign(model=lambda d: d.model.map(LABEL)), "model"),
        "",
        "Skill, mean ± 95 % interval:",
        "",
        md_cells(yc.rename(columns={"skill": "mean", "skill_ci95": "sd"}).assign(model=lambda d: d.model.map(LABEL)), "model"),
        "",
        "![](figures/rq/yield_skill.png)",
        "",
        "![](figures/rq/yield_sites.png)",
        "",
        md_contrasts(sel(con_y).assign(model=lambda d: d.model.map(LABEL)), ["model"]),
        "",
        "Per crop stage (naive cell; establishment before day 60, production 60 to 240, late season after):",
        "",
        "| backbone | stage | RRMSE | persistence RRMSE | skill |",
        "|---|---|---|---|---|",
        *[
            f"| {LABEL[r.model]} | {r.stage} | {r.rrmse:.1f} | {r.persistence_rrmse:.1f} | {r.skill:+.2f} |"
            for _, r in st[(st.cell == "naive") & (st.stage != "all")].iterrows()
        ],
        "",
    ]
    (ROOT / "docs" / f"rq-results-{args.date}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {len(list(out.glob('*.csv')))} CSVs to {out}, {len(list(fig_dir.glob('*.png')))} figures to {fig_dir}, docs/rq-results-{args.date}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
