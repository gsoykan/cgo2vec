"""The prior-design factorial: mapping x centring x role reduction, run and compared.

The RQ1 priors sit on three knobs that are not Stage B settings and that ``grid.py`` does
not know about:

=========  ===========================================  ==========  ==========
knob       what it changes                               old         new
=========  ===========================================  ==========  ==========
mapping    which CGO concepts a channel gets             the task's   v0.3, a third
                                                         default      ``qualifier`` role
                                                         (v0.1/v0.2)  that breaks the
                                                                      tied channel pairs
center     remove the direction every channel shares     raw          ``conditioner.center``
reduction  how the roles are pooled before projection    ``sum``      ``concat``
=========  ===========================================  ==========  ==========

Every combination is one *design*, named ``{old|new}-{raw|ctr}-{sum|cat}``; ``old-raw-sum``
is exactly the cgo cell of ``fast_rq1``. A design is run as an ordinary grid prefix,
``{prefix}-{design}``, so ``collect_grid.py`` still reads any one of them, and the layout
``grid.Job.run_dir`` writes is untouched. ``naive`` cannot see any of the knobs, so it
runs once, under the base design, and is paired against every design. ``random`` and
``shuffled`` go through the same conditioner as ``cgo`` and therefore run under every
design: they are each design's own content-free controls.

The collector builds one paired table (joined on task, model, variant, seed, holdout, sites,
train_limit), read as a ladder:

1. **mapping**     old -> new, at each of the four (center, reduction) settings;
2. **center**      raw -> ctr, at each of the four (mapping, reduction) settings;
3. **reduction**   sum -> cat, at each of the four (mapping, center) settings;
4. **all**         old-raw-sum -> new-ctr-cat;
5. **main effects** each knob pooled over the other two (the four pairs of 1-3 together);
6. per design, the RQ1 question again: naive/random/shuffled -> cgo.

Plan / emit (defaults are the fast_rq1 budget on the content backbones)::

    uv run python scripts/prior_design.py plan                      # the counts
    uv run python scripts/prior_design.py emit jobs/pd.txt          # for SLURM
    uv run python scripts/prior_design.py run --jobs 2 --smoke       # locally

Cluster (SLURM): the emitted file is in ``run_grid.py --from`` format, so a job
array runs it like the grid, each task with its own ``--start``::

    uv run python scripts/run_grid.py --from jobs/pd.txt --start 0 --count 4 --jobs 4

Collect::

    uv run python scripts/prior_design.py collect --expected jobs/pd.json
    uv run python scripts/prior_design.py collect --baseline-prefix fast_rq1   # reuse the fast_rq1
                                                                               # cells as old-raw-sum

Filters (``--tasks``, ``--models``, ``--arms``, ``--variants``, ``--seeds``, ``--holdouts``,
``--train-limits``, ``--designs``) narrow the factorial the way ``run_grid.py`` does.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_embedding_grid as beg
import collect_grid as cg
from grid import (
    CONDITIONED_ARMS,
    LOG_ROOT,
    NO_HOLDOUT,
    PRESET_EXTRA,
    REFERENCE,
    ROOT,
    TASKS,
    Job,
    count,
    plan,
    referenced_variants,
    resolve_seeds,
)
from run_grid import _run_many

# ── the three knobs ───────────────────────────────────────────────────────────────────
OLD_MAPPING = "${paths.root_dir}/configs/mapping/variable_cgo_mapping_v0.1.yaml"
NEW_MAPPING = "${paths.root_dir}/configs/mapping/variable_cgo_mapping_v0.3.yaml"

KNOBS: dict[str, tuple[str, str]] = {
    "mapping": ("old", "new"),
    "center": ("raw", "ctr"),
    "reduction": ("sum", "cat"),
}
# Every level is explicit: the config defaults moved to the final design of Phase 2
# (v1.1, centred, concat) on 2026-10-22, and ``old-raw-sum`` must stay the fast_rq1 prior.
KNOB_OVERRIDES: dict[tuple[str, str], list[str]] = {
    ("mapping", "old"): [f"data.mapping_path={OLD_MAPPING}"],
    ("mapping", "new"): [f"data.mapping_path={NEW_MAPPING}"],
    ("center", "raw"): ["++model.net.conditioner.center=false"],
    ("center", "ctr"): ["++model.net.conditioner.center=true"],
    ("reduction", "sum"): ["model.net.conditioner.role_reduction=sum"],
    ("reduction", "cat"): ["model.net.conditioner.role_reduction=concat"],
}


@dataclass(frozen=True)
class Design:
    """One setting of the three knobs."""

    mapping: str
    center: str
    reduction: str

    @property
    def key(self) -> str:
        """``old-raw-sum`` and friends: the prefix suffix and the table label."""
        return f"{self.mapping}-{self.center}-{self.reduction}"

    @property
    def overrides(self) -> list[str]:
        """The Hydra overrides that turn a grid cell into this design."""
        return [
            *KNOB_OVERRIDES[("mapping", self.mapping)],
            *KNOB_OVERRIDES[("center", self.center)],
            *KNOB_OVERRIDES[("reduction", self.reduction)],
        ]

    def prefix(self, prefix: str) -> str:
        """The grid prefix this design's runs live under."""
        return f"{prefix}-{self.key}"

    def with_knob(self, knob: str, level: str) -> Design:
        """A copy with one knob changed."""
        return Design(**{**self.__dict__, knob: level})

    @staticmethod
    def parse(key: str) -> Design:
        m, c, r = key.split("-")
        d = Design(m, c, r)
        if d not in DESIGNS:
            raise ValueError(f"unknown design {key!r}; known: {[x.key for x in DESIGNS]}")
        return d


DESIGNS: tuple[Design, ...] = tuple(
    Design(m, c, r) for m, c, r in itertools.product(*KNOBS.values())
)
BASE = DESIGNS[0]  # old-raw-sum: the fast_rq1 cgo cell
FULL = DESIGNS[-1]  # new-ctr-cat
DESIGN_KEYS = [d.key for d in DESIGNS]

# ── defaults: the fast_rq1 budget on the backbones that can speak to the prior ────────
DEFAULTS: dict = {
    "tasks": ["forecast"],
    "models": ["itransformer", "patchtst", "dlinear"],
    "arms": ["naive", "random", "shuffled", "cgo"],
    "variants": [REFERENCE],
    "seeds": [1, 2, 3],
    "holdouts": [NO_HOLDOUT],
    "train_limits": [0.1],
}
EXTRA = list(PRESET_EXTRA["fast_rq1"])


# ── planning ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Cell:
    """A grid job under one design."""

    design: Design
    job: Job

    def task_name(self, prefix: str) -> str:
        return self.job.task_name(self.design.prefix(prefix))

    def run_dir(self, prefix: str, log_root: Path = LOG_ROOT) -> Path:
        return self.job.run_dir(self.design.prefix(prefix), log_root)

    def overrides(
        self,
        prefix: str,
        smoke: bool = False,
        extra: list[str] = (),
        extra_conditioned: list[str] = (),
    ) -> list[str]:
        """The cell, the design, then ``extra`` for every arm and ``extra_conditioned`` for
        random/shuffled/cgo only (naive has no conditioner keys to override)."""
        # The design knobs are conditioner (and mapping) settings: naive has no
        # conditioner, so it takes none of them and is the same run under every design.
        conditioned = self.job.arm in CONDITIONED_ARMS
        out = [
            *self.job.overrides(self.design.prefix(prefix), smoke),
            *(self.design.overrides if conditioned else []),
            *extra,
        ]
        if conditioned:
            out.extend(extra_conditioned)
        return out

    def command(self, prefix: str, smoke: bool = False, **kw) -> list[str]:
        return ["uv", "run", "python", "src/train.py", *self.overrides(prefix, smoke, **kw)]

    def is_done(self, prefix: str, log_root: Path = LOG_ROOT) -> bool:
        return self.job.is_done(self.design.prefix(prefix), log_root)


def plan_designs(designs: list[Design] | None = None, **filters) -> list[Cell]:
    """Every (design, job): naive once under the base design, the conditioned arms per design.

    :param designs: Designs to run, default all eight.
    :param filters: ``grid.plan`` filters; unspecified ones take :data:`DEFAULTS`.
    """
    f = {**DEFAULTS, **{k: v for k, v in filters.items() if v is not None}}
    designs = list(designs or DESIGNS)
    jobs = plan(**f)
    cells: list[Cell] = []
    for job in jobs:
        if job.arm == "naive":
            # naive is blind to every knob: one run, under the base design
            cells.append(Cell(BASE, job))
        else:
            cells.extend(Cell(d, job) for d in designs)
    return cells


def _emit(
    cells: list[Cell],
    prefix: str,
    path: Path,
    smoke: bool,
    extra: list[str],
    extra_cond: list[str],
) -> None:
    """The ``run_grid.py --from`` job list, plus the json twin the collector checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for c in cells:
            ov = c.overrides(prefix, smoke, extra, extra_cond)
            fh.write(c.task_name(prefix) + "\t" + " ".join(ov) + "\n")
    meta = {
        "prefix": prefix,
        "smoke": smoke,
        "extra": extra,
        "extra_conditioned": extra_cond,
        "designs": [c.design.key for c in cells],
        "jobs": [c.job.to_dict() for c in cells],
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {len(cells)} jobs to {path} (+ {path.with_suffix('.json').name})")


# ── collecting ────────────────────────────────────────────────────────────────────────
JOIN = ["task", "model", "variant", "seed", "holdout", "sites", "train_limit"]


def scan_designs(
    prefix: str, log_root: Path = LOG_ROOT, min_epochs: int = 0, baseline_prefix: str | None = None
) -> pd.DataFrame:
    """Every completed run of every design, with the knob columns attached.

    :param baseline_prefix: A plain grid prefix (``fast_rq1``) whose cells stand in for the
        base design, for whatever ``{prefix}-old-raw-sum`` does not have itself.
    """
    parts = []
    for d in DESIGNS:
        df = cg.scan(d.prefix(prefix), log_root, min_epochs)
        if d == BASE and baseline_prefix:
            extra = cg.scan(baseline_prefix, log_root, min_epochs)
            if not extra.empty:
                df = pd.concat([df, extra], ignore_index=True).drop_duplicates(
                    cg.KEYS, keep="first"
                )
        if df.empty:
            continue
        df = df.assign(design=d.key, mapping=d.mapping, center=d.center, reduction=d.reduction)
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    # naive ran once; copy it into every design so the per-design naive -> cgo pair exists
    naive = df[df.arm == "naive"]
    if not naive.empty:
        copies = [
            naive.assign(design=d.key, mapping=d.mapping, center=d.center, reduction=d.reduction)
            for d in DESIGNS
            if d != BASE
        ]
        df = pd.concat([df, *copies], ignore_index=True)
    return df


def _pair(
    a: pd.DataFrame, b: pd.DataFrame, name: str, group: str, on: list[str] | None = None
) -> pd.DataFrame:
    """One paired contrast ``a -> b`` joined on ``on`` (default :data:`JOIN`); ``group`` names the rung."""
    if a.empty or b.empty:
        return pd.DataFrame()
    j = a.merge(b, on=on or JOIN, suffixes=("_base", "_aware"))
    if (
        "variant" not in j.columns
    ):  # joined across variants (naive has none): label by the aware side
        j["variant"] = j["variant_aware"]
    rows = []
    for (task, model, variant, sites, limit), g in j.groupby(
        ["task", "model", "variant", "sites", "train_limit"], sort=False
    ):
        for metric in cg.METRICS[task]:
            cb, ca = f"{metric}_base", f"{metric}_aware"
            if cb not in g or ca not in g:
                continue
            pair = g[[cb, ca]].dropna()
            if pair.empty:
                continue
            d = (pair[ca] - pair[cb]).tolist()
            better = [x > 0 for x in d] if cg._higher_is_better(metric) else [x < 0 for x in d]
            base_mean = pair[cb].mean()
            rows.append(
                {
                    "rung": group,
                    "contrast": name,
                    "task": task,
                    "model": model,
                    "variant": variant,
                    "sites": sites,
                    "train_limit": limit,
                    "metric": metric,
                    "n_pairs": len(d),
                    "base_mean": base_mean,
                    "aware_mean": pair[ca].mean(),
                    "delta_mean": sum(d) / len(d),
                    "delta_median": pd.Series(d).median(),
                    "delta_rel": (sum(d) / len(d)) / base_mean if base_mean else float("nan"),
                    "win_rate": sum(better) / len(d),
                    "p_wilcoxon": cg._wilcoxon_p(d),
                }
            )
    return pd.DataFrame(rows)


def _cell(df: pd.DataFrame, design: Design, arm: str) -> pd.DataFrame:
    return df[(df.design == design.key) & (df.arm == arm)]


def ladder(df: pd.DataFrame) -> pd.DataFrame:
    """The paired ladder on the cgo arm, the main effects, and the per-design RQ1 pairs."""
    parts: list[pd.DataFrame] = []
    cgo = df[df.arm == "cgo"]

    # rungs 1-3: one knob at a time, at every setting of the other two
    for knob, (lo, hi) in KNOBS.items():
        pooled_a, pooled_b = [], []
        for d in DESIGNS:
            if getattr(d, knob) != lo:
                continue
            e = d.with_knob(knob, hi)
            a, b = _cell(cgo, d, "cgo"), _cell(cgo, e, "cgo")
            parts.append(_pair(a, b, f"{knob}: {d.key} -> {e.key}", knob))
            pooled_a.append(a)
            pooled_b.append(b)
        # rung 5: the main effect, every pair of the knob pooled (joined within its setting)
        if pooled_a and pooled_b:
            a = pd.concat(pooled_a, ignore_index=True)
            b = pd.concat(pooled_b, ignore_index=True)
            # keep the pairing within the other knobs' setting: join on them too
            others = [k for k in KNOBS if k != knob]
            a = a.rename(columns={k: f"{k}__pair" for k in others})
            b = b.rename(columns={k: f"{k}__pair" for k in others})
            keep = JOIN + [f"{k}__pair" for k in others]
            parts.append(
                _pair(a, b, f"{knob}: {lo} -> {hi} (main effect)", "main effect", on=keep)
            )

    # rung 4: everything at once
    parts.append(
        _pair(
            _cell(cgo, BASE, "cgo"),
            _cell(cgo, FULL, "cgo"),
            f"all: {BASE.key} -> {FULL.key}",
            "all",
        )
    )

    # rung 6: the RQ1 question inside every design. The controls carry no variant of their
    # own (naive: none; random/shuffled: the reference table), so they pair with every cgo
    # variant on the remaining keys, as collect_grid does.
    across = [k for k in JOIN if k != "variant"]
    for d in DESIGNS:
        for ctrl in ("naive", "random", "shuffled"):
            parts.append(
                _pair(
                    _cell(df, d, ctrl),
                    _cell(cgo, d, "cgo"),
                    f"{ctrl} -> cgo @ {d.key}",
                    f"rq1 @ {d.key}",
                    on=across,
                )
            )
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarize_designs(df: pd.DataFrame) -> pd.DataFrame:
    """Per (task, model, design, arm, variant, metric): n, mean, std, median."""
    rows = []
    keys = ["task", "model", "design", "arm", "variant", "sites", "train_limit"]
    for key, g in df.groupby(keys, sort=False):
        task = key[0]
        for metric in cg.METRICS[task] + cg.DIAG:
            if metric not in g or g[metric].isna().all():
                continue
            v = g[metric].dropna()
            rows.append(
                dict(
                    zip(keys, key, strict=True),
                    metric=metric,
                    n=len(v),
                    mean=v.mean(),
                    std=v.std(ddof=1) if len(v) > 1 else float("nan"),
                    median=v.median(),
                )
            )
    return pd.DataFrame(rows)


def markdown(summary: pd.DataFrame, lad: pd.DataFrame, prefix: str) -> str:
    """Per task: the design x model table on the headline metric, then the ladder."""
    f = cg._fmt
    out = [
        f"# prior design `{prefix}`\n",
        "designs: `mapping-center-reduction`, " + ", ".join(f"`{k}`" for k in DESIGN_KEYS) + "\n",
    ]
    for task, t in TASKS.items():
        s = (
            summary[(summary.task == task) & (summary.metric == t.headline)]
            if not summary.empty
            else summary
        )
        if s.empty:
            continue
        out.append(f"## {task}: `{t.headline}` (mean +- std, n), cgo arm per design\n")
        for (variant, sites, limit), sg in s[s.arm == "cgo"].groupby(
            ["variant", "sites", "train_limit"], sort=False
        ):
            out.append(f"variant `{variant}`, sites `{sites}`, train_limit `{limit}`\n")
            designs = [k for k in DESIGN_KEYS if k in set(sg.design)]
            out.append("| model | naive | " + " | ".join(designs) + " |")
            out.append("|---|---|" + "---|" * len(designs))
            for model in [m.key for m in t.models]:
                nv = s[(s.model == model) & (s.arm == "naive") & (s.design == BASE.key)]
                cells = [
                    "" if nv.empty else f"{f(nv['mean'].iloc[0])} +- {f(nv['std'].iloc[0], 2)}"
                ]
                for dk in designs:
                    r = sg[(sg.model == model) & (sg.design == dk)]
                    cells.append(
                        ""
                        if r.empty
                        else f"{f(r['mean'].iloc[0])} +- {f(r['std'].iloc[0], 2)} ({int(r['n'].iloc[0])})"
                    )
                if any(cells):
                    out.append(f"| {model} | " + " | ".join(cells) + " |")
            out.append("")
        c = lad[(lad.task == task) & (lad.metric == t.headline)] if not lad.empty else lad
        if c.empty:
            continue
        out.append(
            f"### {task}: paired ladder on `{t.headline}` (delta = after - before; negative = better unless r2)\n"
        )
        out.append("| rung | contrast | model | variant | n | before | delta | rel | win | p |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in c.itertuples(index=False):
            out.append(
                f"| {r.rung} | {r.contrast} | {r.model} | {r.variant} | {r.n_pairs} | {f(r.base_mean)} "
                f"| {f(r.delta_mean)} | {f(100 * r.delta_rel, 3)}% | {f(r.win_rate, 2)} | {f(r.p_wilcoxon, 2)} |"
            )
        out.append("")
    return "\n".join(out)


# ── CLI ───────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--prefix", default="pd", help="log prefix family: logs/grid/<prefix>-<design>/"
    )
    ap.add_argument("--log-root", default=str(LOG_ROOT))
    g = ap.add_argument_group("filters (comma lists; defaults are the fast_rq1 budget)")
    g.add_argument("--designs", help=f"default all: {','.join(DESIGN_KEYS)}")
    g.add_argument("--tasks")
    g.add_argument("--models")
    g.add_argument("--arms")
    g.add_argument("--variants")
    g.add_argument("--seeds", help="e.g. 1-3 or 1,2,5")
    g.add_argument("--holdouts")
    g.add_argument("--train-limits", help="e.g. 0.1,1.0; 'full' for all windows")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="print the counts and the commands")
    e = sub.add_parser("emit", help="write the SLURM job list")
    e.add_argument("path")
    r = sub.add_parser("run", help="run locally")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--force", action="store_true")
    for p in (e, r, sub.choices["plan"]):
        p.add_argument("--smoke", action="store_true", help="cpu, 1 epoch, ams only")
        p.add_argument("--extra", help="extra Hydra overrides appended to every run")
        p.add_argument(
            "--extra-conditioned",
            help="overrides for random/shuffled/cgo only, e.g. a local table "
            "'model.net.conditioner.lookup.version=cgo-v2.4' (naive has no conditioner keys)",
        )
        p.add_argument(
            "--no-fast", action="store_true", help="drop the fast_rq1 epoch/stride budget"
        )
    c = sub.add_parser("collect", help="read every design back and build the ladder")
    c.add_argument("--out", help="default outputs/prior_design/<prefix>")
    c.add_argument("--min-epochs", type=int, default=0)
    c.add_argument("--expected", help="the .json twin of an emitted job list")
    c.add_argument(
        "--baseline-prefix", help="plain grid prefix to reuse as old-raw-sum, e.g. fast_rq1"
    )
    return ap


def _filters(args) -> dict:
    out = {}
    for k in ("tasks", "models", "arms", "variants", "holdouts"):
        v = getattr(args, k)
        if v:
            out[k] = v.split(",")
    if args.seeds:
        out["seeds"] = resolve_seeds(args.seeds)
    if args.train_limits:
        out["train_limits"] = [
            None if x == "full" else float(x) for x in args.train_limits.split(",")
        ]
    return out


def main() -> int:
    args = build_parser().parse_args()
    log_root = Path(args.log_root)
    if args.cmd == "collect":
        out = Path(args.out) if args.out else ROOT / "outputs" / "prior_design" / args.prefix
        out.mkdir(parents=True, exist_ok=True)
        df = scan_designs(args.prefix, log_root, args.min_epochs, args.baseline_prefix)
        print(f"{len(df)} completed runs across designs under {log_root / (args.prefix + '-*')}")
        if df.empty:
            return 1
        df.to_csv(out / "runs.csv", index=False)
        summary = summarize_designs(df)
        summary.to_csv(out / "summary.csv", index=False)
        lad = ladder(df)
        lad.to_csv(out / "ladder.csv", index=False)
        if args.expected:
            meta = json.loads(Path(args.expected).read_text(encoding="utf-8"))
            cells = [
                Cell(Design.parse(d), Job(**j))
                for d, j in zip(meta["designs"], meta["jobs"], strict=True)
            ]
            missing = [c for c in cells if not c.is_done(meta["prefix"], log_root)]
            with open(out / "missing_jobs.txt", "w", encoding="utf-8", newline="\n") as fh:
                for c in missing:
                    ov = c.overrides(
                        meta["prefix"],
                        meta.get("smoke", False),
                        meta.get("extra", []),
                        meta.get("extra_conditioned", []),
                    )
                    fh.write(c.task_name(meta["prefix"]) + "\t" + " ".join(ov) + "\n")
            print(
                f"completeness: {len(cells) - len(missing)}/{len(cells)} expected runs found; {len(missing)} listed in {out / 'missing_jobs.txt'}"
            )
        md = markdown(summary, lad, args.prefix)
        (out / "summary.md").write_text(md, encoding="utf-8")
        print(md)
        print(f"\nwritten to {out}")
        return 0

    designs = [Design.parse(k) for k in args.designs.split(",")] if args.designs else None
    cells = plan_designs(designs, **_filters(args))
    extra = ([] if args.no_fast else list(EXTRA)) + shlex.split(args.extra or "")
    extra_cond = shlex.split(args.extra_conditioned or "")
    kw = {"extra": extra, "extra_conditioned": extra_cond}
    jobs_only = [c.job for c in cells]
    print(f"planned {len(cells)} runs under prefixes {args.prefix}-<design>")
    per_design: dict[str, int] = {}
    for c in cells:
        per_design[c.design.key] = per_design.get(c.design.key, 0) + 1
    print("  per design:", "  ".join(f"{k}={n}" for k, n in per_design.items()))
    for task, arms in count(jobs_only).items():
        print(f"  {task:<11}", "  ".join(f"{a}={n}" for a, n in arms.items()))

    if args.cmd == "plan":
        for c in cells:
            print(" ".join(c.command(args.prefix, args.smoke, **kw)))
        return 0

    # A local run may point every cell at another table through the extras (the grid tags
    # are not on a laptop); then the variant on disk is not what the runs read: skip the check.
    retargeted = any(
        o.startswith("model.net.conditioner.lookup.version=") for o in extra + extra_cond
    )
    missing = (
        []
        if retargeted
        else sorted(v for v in referenced_variants(jobs_only) if not beg.exists(v))
    )
    if missing:
        print("missing Stage B variants on disk: " + ", ".join(missing), file=sys.stderr)
        print("build them with:  uv run python scripts/build_embedding_grid.py", file=sys.stderr)
        return 2
    if args.cmd == "emit":
        _emit(cells, args.prefix, Path(args.path), args.smoke, extra, extra_cond)
        return 0

    if not args.force:
        todo = [c for c in cells if not c.is_done(args.prefix, log_root)]
        if len(todo) != len(cells):
            print(f"  {len(cells) - len(todo)} already done, {len(todo)} to run")
        cells = todo
    items = [
        (
            c.task_name(args.prefix),
            c.command(args.prefix, args.smoke, **kw),
            c.run_dir(args.prefix, log_root),
        )
        for c in cells
    ]
    failed = _run_many(items, args.jobs, purge_ckpt=True, log_dir=None)
    if not failed:
        print(
            f"collect with:  uv run python scripts/prior_design.py --prefix {args.prefix} collect"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
