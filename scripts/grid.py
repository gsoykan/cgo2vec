"""The downstream experiment grid, declared once.

Three tasks x backbones x arms x embedding variants x training seeds x held-out
locations. Everything that runs, collects or submits a cell imports it from here, so a
run can never be written under a name the collector does not look for:

- ``run_grid.py``        plans jobs, runs them locally or emits a job list for SLURM;
- ``collect_grid.py``    reads the runs back and builds the paired tables;
- ``build_embedding_grid.py``  builds the Stage B variants the ``cgo`` arm points at.

Arms
----
======== ==================================================================== ==========
arm      what it isolates                                                     variant
======== ==================================================================== ==========
naive    no channel identity (``conditioner: null``)                          none
random   frozen table, same shape/coverage/tying, random geometry             reference
shuffled the CGO vectors, permuted across the mapped channels                 reference
cgo      the CGO vectors, one cell per Stage B variant                        each
======== ==================================================================== ==========

Random and shuffled are paired to the training seed (``random_seed`` / ``shuffle_seed``
= the run's ``seed``), so at seed *s* every arm shares the data order, the imputation
masks and, through the conditioner's forked init, the backbone initialisation.

Names
-----
``task_name`` stays flat (Hydra's job log is ``<output_dir>/<task_name>.log`` and a slash
would point it into a missing directory); the nesting lives in ``hydra.run.dir``::

    task_name  {prefix}__{task}__{model}__{arm}__{variant}__{holdout}__s{seed}
    run dir    logs/grid/{prefix}/{task}/{model}/{arm}/{variant}/{holdout}/s{seed}

A holdout of ``none`` means the pooled chronological split instead of leave-one-location-out.

Presets
-------
======= ============================================================ ======
preset  filters                                                      runs
======= ============================================================ ======
smoke   naive + cgo/reference, seed 1, holdout ams                   49
main5   naive + cgo/reference, seeds 1-5, 15 holdouts                3 675
main    all four arms on the reference variant, seeds 1-20, 15 sites 27 900
full    every cgo variant too                                        74 100
======= ============================================================ ======
"""

from __future__ import annotations

import csv
import glob
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simdata.locations import ALL_LOCATIONS  # noqa: E402

LOG_ROOT = ROOT / "logs" / "grid"

# ── embedding variants (Stage B) ──────────────────────────────────────────────────────
# Two graphs x four walk settings; see configs/embeddings/rdf2vec.yaml for each knob.
VARIANTS: list[tuple[str, str]] = [
    ("plain-base", "CGO alone, baseline"),
    ("plain-filter", "CGO alone, + label filter"),
    ("plain-w6", "CGO alone, + window 6"),
    ("plain-notype", "CGO alone, + rdf:type strip"),
    ("imports-base", "+ imports, baseline"),
    ("imports-filter", "+ imports, + label filter"),
    ("imports-w6", "+ imports, + window 6"),
    ("imports-notype", "+ imports, + rdf:type strip"),
]
VARIANT_KEYS = [k for k, _ in VARIANTS]  # the RDF2Vec walk factorial (``variants: all``)
REFERENCE = "imports-base"  # the settled Stage B default; what random/shuffled permute

# Embedding methods on the reference graph (CGO + imports): the method comparison. Kept
# apart from the walk factorial so ``all`` and the ``full`` preset keep their meaning.
METHOD_VARIANT_DESC: list[tuple[str, str]] = [
    ("owl2vec-base", "OWL2Vec*, + imports, baseline"),
    ("both-concat", "RDF2Vec and OWL2Vec* concatenated (200-d)"),
]
METHOD_VARIANTS = [REFERENCE, *(k for k, _ in METHOD_VARIANT_DESC)]  # the RQ1 method cells
ALL_VARIANT_KEYS = [*VARIANT_KEYS, *(k for k, _ in METHOD_VARIANT_DESC)]

# What a cgo variant reads from Stage B: (lookup methods, lookup mode, the variant whose
# version tag names the table). The RDF2Vec walk variants read their own table; the
# method variants read the reference tag under each method's directory
# (data/artifacts/embeddings/<method>/<tag>), which is what lets ``concat`` join them.
VARIANT_LOOKUP: dict[str, tuple[list[str], str, str]] = {
    "owl2vec-base": (["owl2vec"], "single", REFERENCE),
    "both-concat": (["rdf2vec", "owl2vec"], "concat", REFERENCE),
}


def variant_lookup(variant: str) -> tuple[list[str], str, str]:
    """``(methods, mode, tag_variant)`` for a cgo variant; RDF2Vec single by default."""
    return VARIANT_LOOKUP.get(variant, (["rdf2vec"], "single", variant))


EMB_SEED = 42  # Stage B seed every cgo cell reads
NO_VARIANT = "none"

# Each ablation as (aware cell, its baseline); averaging over the pairs isolates one
# Stage B setting from the other three.
ABLATIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "merge owl:imports",
        [(f"imports-{s}", f"plain-{s}") for s in ("base", "filter", "w6", "notype")],
    ),
    ("label/comment filter", [(f"{g}-filter", f"{g}-base") for g in ("plain", "imports")]),
    ("window 6", [(f"{g}-w6", f"{g}-base") for g in ("plain", "imports")]),
    ("rdf:type strip", [(f"{g}-notype", f"{g}-base") for g in ("plain", "imports")]),
]


def embedding_version(variant: str, seed: int = EMB_SEED) -> str:
    """Stage B version tag of one variant: the ``lookup.version`` a cgo run reads."""
    return f"grid-{variant_lookup(variant)[2]}-s{seed}"


def parse_embedding_version(tag: str) -> tuple[str, int]:
    """Invert :func:`embedding_version`: ``(variant, seed)``."""
    if not tag.startswith("grid-") or "-s" not in tag:
        raise ValueError(f"not a grid embedding version: {tag!r}")
    body, seed = tag[len("grid-") :].rsplit("-s", 1)
    return body, int(seed)


# ── arms, seeds, locations ────────────────────────────────────────────────────────────
ARMS = ("naive", "random", "shuffled", "cgo")
CONDITIONED_ARMS = ("random", "shuffled", "cgo")
SEEDS = tuple(range(1, 21))  # never 0: src/train.py seeds only when cfg.seed is truthy
LOCATIONS = tuple(ALL_LOCATIONS)
NO_HOLDOUT = "none"  # pooled chronological split
ALL_SITES = "all"  # every CSV the data config lists
FULL_TRAIN = "full"  # no train_limit

# The Stage D CSV of one location, as the data config spells it.
SITE_CSV = "${paths.data_dir}/world-sim/referenceSetting/%s_hps_referenceSetting.csv"
# Single-location smoke runs.
SMOKE_CSV = SITE_CSV % "ams"
SMOKE_OVERRIDES = ["trainer=cpu", "trainer.max_epochs=1", f"data.csv_paths=[{SMOKE_CSV}]"]

_RQ_SITES = ["ams", "kir", "uru", "sha", "ven"]
# The yield task's sites: the eight whose simulated crop harvests to the end of the season
# (docs/yield-task.md); configs/data/greenlight_yield.yaml lists the same eight. Yield is
# evaluated by held-out site, four climates among them: maritime, subarctic, dry
# continental, continental.
YIELD_SITES = ["ams", "anc", "ark", "cal", "kir", "mos", "sam", "stp"]
_YIELD_HOLDOUTS = ["ams", "kir", "cal", "sam"]
_ARMS4 = ["naive", "random", "shuffled", "cgo"]
# The backbones whose prior site is not absorbable: the only ones that can speak to the
# ontology's content (Report 3 section 2.3).
_CONTENT_MODELS = ["itransformer", "timexer", "patchtst", "dlinear"]
# The two of them whose channels interact, so a channel's prior can reach another
# channel's forecast (docs/mapping-v1.1/backbone-prior-routes.md): the only backbones on
# which the content question can be asked. RQ2 and RQ3 run these (user, 2026-10-23);
# PatchTST and DLinear are channel-independent and show the identity effect only.
_CROSS_CHANNEL = ["itransformer", "timexer"]
_SEEDS3 = [1, 2, 3]  # the fast pass (run 2026-10-09/10)
_SEEDS5 = [1, 2, 3, 4, 5]  # the default of the RQ experiments since 2026-10-23
# RQ1's backbones per task: the ones whose prior site is not absorbable, plus GRU and
# Linear as negative controls (absorbable sites: their six cells must not differ). For
# imputation only the backbones whose fork imputation() takes the prior.
_CONTROL_MODELS = ["gru", "linear"]
_RQ1_MODELS = {
    "forecast": [*_CONTENT_MODELS, *_CONTROL_MODELS],
    "imputation": ["dlinear", "itransformer", "patchtst"],
    "yield": ["itransformer", "patchtst", *_CONTROL_MODELS],
}

# Named filter sets for ``plan()`` / ``run_grid.py --preset``; explicit flags override keys.
# Runs (cells x seeds x holdouts): smoke 49, main5 3 675, main 27 900, full 74 100.
#
# Two research-question families share the 15-site data and the four arms:
#   fast_*  the quick pass: the last 10% of every site's training windows
#           (train_limit 0.1; val/test untouched), short epochs (PRESET_EXTRA), minimal
#           cells. 162 runs of 5-10 min each. fast_rq3 reads scarcity as 2% vs the 10%
#           cells of fast_rq1.
#   full_*  the same questions at full data and budget; not run until fast_* is read.
PRESETS: dict[str, dict] = {
    # every (task, model) at naive + cgo/reference, one seed, one site: a plumbing check
    "smoke": {
        "arms": ["naive", "cgo"],
        "variants": "reference",
        "seeds": [1],
        "holdouts": ["ams"],
    },
    # the first multi-location pass: naive vs cgo/reference, 5 seeds, full leave-one-location-out
    "main5": {"arms": ["naive", "cgo"], "variants": "reference", "seeds": list(range(1, 6))},
    # the headline table: all four arms on the reference variant, 20 seeds, 15 holdouts
    "main": {"variants": "reference"},
    # the full factorial, every Stage B variant on the cgo arm
    "full": {},
    # RQ1, content and method: does the ontology's content help beyond a per-channel
    # identity, and does the embedding method matter? Six cells per backbone (naive,
    # random, shuffled, cgo x {rdf2vec, owl2vec, both}) on all three tasks, 15 sites pooled.
    # forecast 6 x 6 x 3 = 108, imputation 3 x 6 x 3 = 54, yield 4 x 6 x 3 = 72: 234 runs,
    # of which GRU and Linear (72) are the negative controls.
    "fast_rq1": {
        "models": _RQ1_MODELS,
        "arms": _ARMS4,
        "variants": METHOD_VARIANTS,
        "seeds": _SEEDS3,
        "holdouts": [NO_HOLDOUT],
        "train_limits": [0.1],
    },
    # RQ2, transfer: on a greenhouse never seen in training, five climates (maritime,
    # subarctic, arid continental, humid subtropical, Mediterranean), both methods against
    # the random and shuffled controls, a third of the history. 2 x 5 x 3 x 5 = 150 runs.
    "fast_rq2": {
        "tasks": ["forecast"],
        "models": ["itransformer", "patchtst"],
        "arms": _ARMS4,
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS3,
        "holdouts": _RQ_SITES,
        "train_limits": [0.33],
    },
    # RQ3, data size: the prior's gain as a function of training history, 2%, 33% and
    # 100% of the windows (fast_rq1 supplies the 10% point), all five cells, so the curve
    # shows whether the identity gain fades with data and whether CGO ever separates from
    # shuffled. 3 x 2 x 5 x 3 = 90 runs.
    "fast_rq3": {
        "tasks": ["forecast"],
        "models": ["itransformer", "patchtst"],
        "arms": _ARMS4,
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS3,
        "holdouts": [NO_HOLDOUT],
        "train_limits": [0.02, 0.33, 1.0],
    },
    # The full-budget versions: all training data, default epochs, five held-out climates
    # in RQ2 and RQ3, two scarcity levels in RQ3.
    "full_rq1": {
        "models": _RQ1_MODELS,
        "arms": _ARMS4,
        "variants": METHOD_VARIANTS,
        "seeds": _SEEDS5,
        "holdouts": [NO_HOLDOUT],
    },
    "full_rq2": {
        "tasks": ["forecast"],
        "models": _CONTENT_MODELS,
        "arms": _ARMS4,
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS5,
        "holdouts": _RQ_SITES,
    },
    "full_rq3": {
        "tasks": ["forecast"],
        "models": ["itransformer", "patchtst"],
        "arms": ["naive", "cgo"],
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS5,
        "holdouts": _RQ_SITES,
        "train_limits": [0.1, 0.33],
    },
    # tuned_*  the fast_* questions on the forecast task under the tuned protocol and
    #          backbones (configs/experiment/optimized/): full
    #          history, 50 epochs, the frozen learning rates and widths, three targets per
    #          run. PRESET_EXPERIMENTS routes these presets to the optimized experiment
    #          configs. Every conditioned cell is Phase 2's final design (mapping v1.1,
    #          centred, concat; the configs' defaults since 2026-10-22): the six cells read
    #          naive, random, shuffled, CGO-RDF2Vec, CGO-OWL2Vec*, CGO-both, all "all
    #          together". Imputation and yield are not tuned yet, so tuned_rq1 is the
    #          forecast rows of fast_rq1 only.
    #          Five seeds (the RQ default since 2026-10-23): tuned_rq1 180, tuned_rq2 250,
    #          tuned_rq3 200 (the 100% point is tuned_rq1).
    "tuned_rq1": {
        "tasks": ["forecast"],
        "models": _RQ1_MODELS["forecast"],
        "arms": _ARMS4,
        "variants": METHOD_VARIANTS,
        "seeds": _SEEDS5,
        "holdouts": [NO_HOLDOUT],
    },
    "tuned_rq2": {
        "tasks": ["forecast"],
        "models": _CROSS_CHANNEL,
        "arms": _ARMS4,
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS5,
        "holdouts": _RQ_SITES,
    },
    "tuned_rq3": {
        "tasks": ["forecast"],
        "models": _CROSS_CHANNEL,
        "arms": _ARMS4,
        "variants": [REFERENCE, "owl2vec-base"],
        "seeds": _SEEDS5,
        "holdouts": [NO_HOLDOUT],
        # 0.05 added 2026-10-23 (user): the fast pass showed the prior's gain changing
        # between 2 % and 33 % of the history, so the ladder is denser there.
        "train_limits": [0.02, 0.05, 0.1, 0.33],
    },
    # RQ1's yield rows, evaluated by held-out site on the eight healthy sites (the
    # chronological test window is the harvest plateau; docs/yield-task.md). The six
    # forecast backbones, grouped as in RQ1 by how they handle the prior.
    # 4 holdouts x 6 cells x 6 backbones x 5 seeds = 720 runs.
    "tuned_rq1_yield": {
        "tasks": ["yield"],
        "models": _RQ1_MODELS["forecast"],
        "arms": _ARMS4,
        "variants": METHOD_VARIANTS,
        "seeds": _SEEDS5,
        "holdouts": _YIELD_HOLDOUTS,
    },
    # RQ1's imputation rows under the tuned protocol: the three imputation backbones
    # (no TimeXer, GRU or Linear imputer), chronological, 15 sites. 3 x 6 x 5 = 90 runs.
    "tuned_rq1_imputation": {
        "tasks": ["imputation"],
        "models": _RQ1_MODELS["imputation"],
        "arms": _ARMS4,
        "variants": METHOD_VARIANTS,
        "seeds": _SEEDS5,
        "holdouts": [NO_HOLDOUT],
    },
}

# Which experiment configs a preset trains. ``loco`` is the plain loco_<task>_<model>_<arm>
# family; ``optimized`` is configs/experiment/optimized/<task>_<model>_<arm>.yaml, the same
# cell under the tuned protocol and backbone settings (forecast only so far).
EXPERIMENT_SETS = ("loco", "optimized")
PRESET_EXPERIMENTS: dict[str, str] = {p: "optimized" for p in PRESETS if p.startswith("tuned_")}


def experiment_name(loco_experiment: str, experiment_set: str = "loco") -> str:
    """The experiment config of a cell in one experiment set."""
    if experiment_set not in EXPERIMENT_SETS:
        raise ValueError(
            f"experiment_set must be one of {EXPERIMENT_SETS}, got {experiment_set!r}"
        )
    if experiment_set == "loco":
        return loco_experiment
    return "optimized/" + loco_experiment.removeprefix("loco_")


# Hydra overrides a preset adds to every one of its runs (run_grid.py appends them, then
# any --extra). The fast pass trades resolution for time: every 12th window, a quarter of
# the validation windows (evenly spaced; the test set stays whole so fast and full results
# compare), batch 64, at most 15 epochs, early stopping after 5 flat ones.
_FAST_EXTRA = [
    "data.stride=12",
    "data.val_limit=0.25",
    "data.batch_size=64",
    "trainer.max_epochs=15",
    "callbacks.early_stopping.patience=5",
]
PRESET_EXTRA: dict[str, list[str]] = {p: _FAST_EXTRA for p in PRESETS if p.startswith("fast_")}


# ── models per task ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Model:
    """One backbone in one task, named by its experiment configs."""

    key: str
    naive: str
    cgo: str | None = None

    @property
    def conditionable(self) -> bool:
        """Whether a CGO prior has a site in this backbone (random/shuffled/cgo arms)."""
        return self.cgo is not None

    def experiment(self, arm: str) -> str | None:
        """Experiment config for an arm, or None if the arm does not exist here."""
        if arm == "naive":
            return self.naive
        return self.cgo


@dataclass(frozen=True)
class Task:
    """One downstream task and its backbones."""

    key: str
    models: tuple[Model, ...]
    headline: str  # the metric the summary tables lead with

    def model(self, key: str) -> Model:
        """Look a backbone up by key."""
        for m in self.models:
            if m.key == key:
                return m
        raise KeyError(f"{self.key} has no model {key!r}; known: {[m.key for m in self.models]}")


def _models(task: str, naive: Iterable[str], cgo: Iterable[str]) -> tuple[Model, ...]:
    cgo = set(cgo)
    return tuple(
        Model(
            key=k,
            naive=f"loco_{task}_{k}_naive",
            cgo=f"loco_{task}_{k}_cgo" if k in cgo else None,
        )
        for k in naive
    )


_FORECAST = [
    "gru",
    "linear",
    "tcn",
    "dlinear",
    "itransformer",
    "patchtst",
    "crossformer",
    "timexer",
    "transformer",
    "timesnet",
]
# timesnet has no prior site (naive only).
_FORECAST_CGO = [m for m in _FORECAST if m != "timesnet"]
# The fork's imputation() takes prior= on exactly these four.
_IMP_CGO = ["dlinear", "itransformer", "patchtst", "crossformer"]
_IMPUTATION = [*_IMP_CGO, "timesnet", "transformer", "linear"]

TASKS: dict[str, Task] = {
    "forecast": Task(
        "forecast",
        _models("forecast", _FORECAST, _FORECAST_CGO),
        headline="test/phys/rrmse_tAir",
    ),
    "yield": Task(
        "yield",
        _models("yield", _FORECAST, _FORECAST_CGO),
        headline="test/phys/rrmse_mcFruitHar",
    ),
    "imputation": Task(
        "imputation",
        _models("imputation", _IMPUTATION, _IMP_CGO),
        headline="test/phys/nrmse_scored_mean",
    ),
}


# ── jobs ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Job:
    """One training run: a cell of the grid at one seed and one held-out location."""

    task: str
    model: str
    arm: str
    variant: str
    holdout: str
    seed: int
    # ``+``-joined location codes whose CSVs the run loads (``all`` = the data config's list).
    sites: str = ALL_SITES
    # Fraction of each series' training windows kept (``data.train_limit``); None = all.
    train_limit: float | None = None

    @property
    def limit_tag(self) -> str:
        """``full`` or ``tl<fraction>``: the train_limit as a name segment."""
        return FULL_TRAIN if self.train_limit is None else f"tl{self.train_limit:g}"

    def task_name(self, prefix: str) -> str:
        """Flat Hydra ``task_name``; see the module docstring for why it is flat."""
        return (
            f"{prefix}__{self.task}__{self.model}__{self.arm}__{self.variant}__{self.holdout}"
            f"__{self.sites}__{self.limit_tag}__s{self.seed}"
        )

    def run_dir(self, prefix: str, log_root: Path = LOG_ROOT) -> Path:
        """Where Hydra writes the run (``hydra.run.dir``)."""
        return (
            log_root
            / prefix
            / self.task
            / self.model
            / self.arm
            / self.variant
            / self.holdout
            / self.sites
            / self.limit_tag
            / f"s{self.seed}"
        )

    @property
    def experiment(self) -> str:
        """The experiment config this cell trains."""
        exp = TASKS[self.task].model(self.model).experiment(self.arm)
        if exp is None:
            raise ValueError(f"{self.task}/{self.model} has no {self.arm} arm")
        return exp

    def overrides(
        self,
        prefix: str,
        smoke: bool = False,
        log_root: Path = LOG_ROOT,
        experiment_set: str = "loco",
    ) -> list[str]:
        """The Hydra command-line overrides that train this cell."""
        run_dir = self.run_dir(prefix, log_root)
        try:
            run_dir_s = run_dir.relative_to(ROOT).as_posix()
        except ValueError:
            run_dir_s = run_dir.as_posix()
        out = [
            f"experiment={experiment_name(self.experiment, experiment_set)}",
            f"seed={self.seed}",
            f"task_name={self.task_name(prefix)}",
            f"hydra.run.dir={run_dir_s}",
            "callbacks.model_checkpoint.save_last=false",
        ]
        if self.holdout == NO_HOLDOUT:
            out.append("data.split_strategy=chronological")
        else:
            out.append(f"data.holdout_locations=[{self.holdout}]")
        if self.sites != ALL_SITES:
            csvs = ",".join(SITE_CSV % c for c in self.sites.split("+"))
            out.append(f"data.csv_paths=[{csvs}]")
        if self.train_limit is not None:
            out.append(f"data.train_limit={self.train_limit:g}")
        if self.arm == "cgo":
            out.append(f"model.net.conditioner.lookup.version={embedding_version(self.variant)}")
            methods, mode, _ = variant_lookup(self.variant)
            if methods != ["rdf2vec"]:
                out.append("model.net.conditioner.lookup.methods=[" + ",".join(methods) + "]")
                out.append(f"model.net.conditioner.lookup.mode={mode}")
        elif self.arm == "random":
            out.append(f"model.net.conditioner.lookup.version={embedding_version(self.variant)}")
            out.append(f"++model.net.conditioner.lookup.random_seed={self.seed}")
        elif self.arm == "shuffled":
            out.append(f"model.net.conditioner.lookup.version={embedding_version(self.variant)}")
            out.append(f"++model.net.conditioner.shuffle_seed={self.seed}")
        if smoke:
            out.extend(SMOKE_OVERRIDES)
        return out

    def command(
        self,
        prefix: str,
        smoke: bool = False,
        log_root: Path = LOG_ROOT,
        experiment_set: str = "loco",
    ) -> list[str]:
        """The full ``uv run python src/train.py ...`` argv."""
        overrides = self.overrides(prefix, smoke, log_root, experiment_set)
        return ["uv", "run", "python", "src/train.py", *overrides]

    def metrics_file(self, prefix: str, log_root: Path = LOG_ROOT) -> Path | None:
        """The highest CSVLogger version that reached the test stage, or None."""
        return completed_metrics(self.run_dir(prefix, log_root))

    def is_done(self, prefix: str, log_root: Path = LOG_ROOT) -> bool:
        """Whether a completed run (one that logged ``test/loss``) exists."""
        return self.metrics_file(prefix, log_root) is not None

    def to_dict(self) -> dict:
        """Plain dict, for ``jobs.json``."""
        return asdict(self)


def completed_metrics(run_dir: Path) -> Path | None:
    """The highest ``csv/version_N/metrics.csv`` under a run dir with a test row."""
    hits = glob.glob(os.path.join(str(run_dir), "csv", "version_*", "metrics.csv"))
    for path in sorted(hits, key=lambda p: int(Path(p).parent.name.split("_")[-1]), reverse=True):
        with open(path, encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if "test/loss" not in (reader.fieldnames or []):
                continue
            if any(row.get("test/loss") not in (None, "") for row in reader):
                return Path(path)
    return None


def parse_task_name(name: str) -> tuple[str, Job]:
    """Invert :meth:`Job.task_name`: ``(prefix, job)``."""
    parts = name.split("__")
    if len(parts) != 9 or not parts[8].startswith("s"):
        raise ValueError(f"not a grid task name: {name!r}")
    prefix, task, model, arm, variant, holdout, sites, limit, seed = parts
    return prefix, Job(
        task, model, arm, variant, holdout, int(seed[1:]), sites, parse_limit_tag(limit)
    )


def parse_limit_tag(tag: str) -> float | None:
    """Invert :attr:`Job.limit_tag`."""
    if tag == FULL_TRAIN:
        return None
    if not tag.startswith("tl"):
        raise ValueError(f"not a train_limit tag: {tag!r}")
    return float(tag[2:])


def _as_list(value, default: Iterable) -> list:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [v for v in value.split(",") if v]
    return list(value)


def resolve_variants(spec) -> list[str]:
    """``'all'``, ``'reference'``, a comma list or an iterable of variant keys."""
    if spec is None or spec == "all":
        return list(VARIANT_KEYS)
    if spec == "reference":
        return [REFERENCE]
    keys = _as_list(spec, VARIANT_KEYS)
    unknown = [k for k in keys if k not in ALL_VARIANT_KEYS]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; known: {ALL_VARIANT_KEYS}")
    return keys


def resolve_seeds(spec) -> list[int]:
    """``'1-20'``, ``'1,2,5'``, an int iterable, or None for all of ``SEEDS``."""
    if spec is None:
        return list(SEEDS)
    if isinstance(spec, str):
        out: list[int] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(part))
        seeds = out
    else:
        seeds = [int(s) for s in spec]
    if seeds and min(seeds) < 1:
        raise ValueError("seeds must be >= 1: src/train.py does not seed when seed is 0")
    return seeds


def plan(
    *,
    tasks=None,
    models=None,
    arms=None,
    variants="all",
    seeds=None,
    holdouts=None,
    sites=ALL_SITES,
    train_limits=None,
) -> list[Job]:
    """Every cell the filters admit, cheap-first within a task (naive before cgo).

    :param tasks: Task keys, default all three.
    :param models: Backbone keys (one list, or ``{task: list}``), default every backbone
        of each selected task.
    :param arms: Arms, default all four.
    :param variants: ``'all'`` | ``'reference'`` | keys; applies to the cgo arm only.
    :param seeds: Training seeds, default 1..20.
    :param holdouts: Held-out location codes, default all 15; ``'none'`` = pooled split.
    :param sites: ``+``-joined location codes to load, default ``'all'``.
    :param train_limits: Train-window fractions to run, default ``[None]`` (all windows).
    """
    tasks = _as_list(tasks, TASKS)
    arms = _as_list(arms, ARMS)
    variants = resolve_variants(variants)
    seeds = resolve_seeds(seeds)
    holdouts = _as_list(holdouts, LOCATIONS)
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; known: {list(TASKS)}")
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; known: {list(ARMS)}")
    unknown = [h for h in holdouts if h not in LOCATIONS and h != NO_HOLDOUT]
    if unknown:
        raise ValueError(f"unknown holdouts {unknown}; known: {list(LOCATIONS)} or {NO_HOLDOUT!r}")
    sites = sites or ALL_SITES
    unknown = [c for c in sites.split("+") if c not in LOCATIONS and sites != ALL_SITES]
    if unknown:
        raise ValueError(f"unknown sites {unknown}; known: {list(LOCATIONS)} or {ALL_SITES!r}")
    limits = list(train_limits) if train_limits else [None]

    if models is not None:
        known = {m.key for t in TASKS.values() for m in t.models}
        listed = (
            [m for ms in models.values() for m in _as_list(ms, [])]
            if isinstance(models, dict)
            else _as_list(models, [])
        )
        unknown = [m for m in listed if m not in known]
        if unknown:
            raise ValueError(f"unknown models {unknown}; known: {sorted(known)}")

    jobs: list[Job] = []
    for task_key in tasks:
        task = TASKS[task_key]
        available = [m.key for m in task.models]
        # A model filter applies across tasks; a backbone a task lacks is simply skipped.
        # ``models`` is one list for every task, or a {task: list} with its own per task.
        per_task = models.get(task_key) if isinstance(models, dict) else models
        wanted = [m for m in _as_list(per_task, available) if m in available]
        for mk in wanted:
            model = task.model(mk)
            for arm in ARMS:  # fixed order, filtered: naive, random, shuffled, cgo
                if arm not in arms or model.experiment(arm) is None:
                    continue
                if arm == "naive":
                    cell_variants = [NO_VARIANT]
                elif arm == "cgo":
                    cell_variants = variants
                else:
                    cell_variants = [REFERENCE]
                for variant in cell_variants:
                    for holdout in holdouts:
                        for limit in limits:
                            for seed in seeds:
                                jobs.append(
                                    Job(task_key, mk, arm, variant, holdout, seed, sites, limit)
                                )
    return jobs


def count(jobs: list[Job]) -> dict[str, dict[str, int]]:
    """``{task: {arm: n}}`` plus a ``total`` row, for the budget printout."""
    out: dict[str, dict[str, int]] = {}
    for j in jobs:
        out.setdefault(j.task, {}).setdefault(j.arm, 0)
        out[j.task][j.arm] += 1
    for task in out:
        out[task]["total"] = sum(out[task].values())
    return out


def referenced_versions(jobs: list[Job]) -> set[str]:
    """Every Stage B version tag the jobs' conditioned arms read."""
    return {embedding_version(j.variant) for j in jobs if j.arm in CONDITIONED_ARMS}


def referenced_variants(jobs: list[Job]) -> set[str]:
    """Every cgo variant the jobs' conditioned arms read (random/shuffled: the reference)."""
    return {j.variant for j in jobs if j.arm in CONDITIONED_ARMS}


if __name__ == "__main__":
    full = plan()
    print(f"full factorial: {len(full)} runs")
    for task, arms_ in count(full).items():
        print(f"  {task:<11}", "  ".join(f"{a}={n}" for a, n in arms_.items()))
