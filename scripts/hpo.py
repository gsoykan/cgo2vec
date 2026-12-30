"""Hyperparameter search for the naive forecasting backbones, before the RQ runs.

The fast pass underfits: about 2,000 optimizer steps per run (10 % of the history,
stride 12, batch 64, 15 epochs), and most runs had their best validation epoch in the
last two. This script tunes the naive arm of each content backbone on the full training
history, on validation data only, so the result can be frozen and reused unchanged for
the random, shuffled and cgo arms.

Protocol (``PROTOCOL``, the same for every trial and backbone): 15 sites pooled,
chronological split, ``train_limit=1``, stride 12, a quarter of the validation windows,
batch 128, AdamW with weight decay 0.01, an epoch budget per backbone (``BUDGET``),
ReduceLROnPlateau (factor 0.5, patience 3), gradient clipping 0.5, no test. Only the
knobs that address underfitting are searched (``SPACES``): the learning rate and the
capacity (width, feed-forward multiple, depth, patching). Dropout is fixed at 0 and the
head count follows the width (``n_heads``): with 30 trials per backbone, every extra
dimension costs more than it tells. Trial 0 of every study is the reference setting
(``ANCHORS``), trial 1 the current model config, so each study carries its references.

Objective: ``val/phys/rrmse_tAir`` at the epoch of the lowest ``val/loss`` (minimise),
one seed per trial. Differences between the top trials are of the order of the seed
noise, so ``confirm`` reruns the top trials with more seeds and ``freeze`` then takes the
best mean, not the best single run.

A study is driven by one or more *workers*, each a process with one GPU that runs its
trials one after another::

    uv run python scripts/hpo.py plan    --model itransformer     # trial 0's command
    uv run python scripts/hpo.py run     --model itransformer --n-trials 16            # one worker
    uv run python scripts/hpo.py run     --model itransformer --n-trials 4 --worker 2  # one of several
    uv run python scripts/hpo.py run     --model patchtst --n-trials 2 --smoke  # local check
    uv run python scripts/hpo.py confirm --model itransformer --top 2 --seeds 2
    uv run python scripts/hpo.py report  --model itransformer
    uv run python scripts/hpo.py freeze  --model itransformer    # -> configs/hpo/itransformer.yaml
    uv run python scripts/hpo.py test    --model itransformer --seeds 1 2 3   # frozen config, test on
    uv run python scripts/hpo.py test-report
    uv run python scripts/hpo.py emit-experiments   # -> configs/experiment/optimized/, for the grid

Cluster (SLURM): submit an array of single-GPU workers (``run --worker K``) and a
confirmation job that depends on it. Single GPUs schedule far sooner than full nodes.

The study's state is a JSONL log, one line per finished trial: ``logs/hpo/<model>.jsonl``
for a lone worker, ``<model>.w<K>.jsonl`` for worker ``K``. Every worker replays *all*
logs into an in-memory study before each trial it asks for, so the sampler sees what the
other workers have finished (the pinned Optuna 2.10 has no journal storage, and its
SQLite storage fails under SQLAlchemy 2). ``--n-trials`` counts a worker's own complete
trials, so rerunning after a timeout or a failure tops it up. Worker ``K`` owns trial ids
``K*100`` to ``K*100+99``; worker 0 (or a lone worker) seeds the reference anchor, worker 1
(or the lone worker) the current config. ``confirm`` logs to ``<model>.confirm.jsonl``
and skips (trial, seed) pairs it already has. Trial runs land in
``logs/hpo/<model>/t<NNN>/`` (``t<NNN>-s<seed>/`` for confirmation seeds). Smoke studies
live under ``logs/hpo/smoke/``.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grid import SMOKE_OVERRIDES, TASKS  # noqa: E402
from run_grid import _run_many, _run_one, visible_gpus  # noqa: E402

HPO_ROOT = ROOT / "logs" / "hpo"
FROZEN_DIR = ROOT / "configs" / "hpo"

MODELS: tuple[str, ...] = ("itransformer", "patchtst", "timexer", "dlinear")
TARGETS: tuple[str, ...] = ("tAir", "vpAir", "co2Air")
OBJECTIVE = "val/phys/rrmse_tAir"
SEED = 1  # the search seed; confirmation adds more
CONFIRM_SEEDS = (2,)
LOOKBACK = 192  # data.lookback of the forecast task; every patch length must divide it

# One schedule for every backbone (DLinear's config has none).
SCHEDULER = (
    "model.scheduler={_target_:torch.optim.lr_scheduler.ReduceLROnPlateau,"
    "_partial_:true,mode:min,factor:0.5,patience:3}"
)
PROTOCOL: list[str] = [
    "data.split_strategy=chronological",
    "data.train_limit=1",
    "data.stride=12",
    "data.val_limit=0.25",
    "data.num_workers=6",
    "data.pin_memory=true",
    "data.persistent_workers=true",
    # Fixed, not searched: batch and weight decay are entangled with the learning rate
    # and matter less than it; the reference AdamW weight decay, a batch between the
    # current 64 and the reference 256 (about 690 steps per epoch on the full history).
    "data.batch_size=128",
    "model.optimizer.weight_decay=0.01",
    "++trainer.gradient_clip_val=0.5",
    # The objective is read from metrics.csv, and nothing is tested: no checkpoints.
    "callbacks.model_checkpoint=null",
    "++trainer.enable_checkpointing=false",
    "test=false",
    SCHEDULER,
]
# Local plumbing check: one site, one CPU epoch on a sliver of the data.
SMOKE: list[str] = [
    *SMOKE_OVERRIDES,
    "data.train_limit=0.05",
    "data.val_limit=0.05",
    "data.num_workers=0",
    "data.pin_memory=false",
    "data.persistent_workers=false",
]
# Fixed for the transformers. The reference setting trains with
# dropout 0: 0.1 left the train loss high in that earlier work, and underfitting, not overfitting, is the problem here too.
DROPOUT = 0.0

# Epoch budget per backbone: (trainer.max_epochs, early-stopping patience). Timed on an
# A100 at full history, batch 128: iTransformer d512 takes 13 s per epoch, so it and
# DLinear get the full budget; PatchTST and TimeXer attend over 22 x 23 patch tokens and
# cost minutes per epoch at d512, so their budget and width (SPACES) are capped to fit the
# search into one afternoon.
BUDGET: dict[str, tuple[int, int]] = {
    "itransformer": (50, 15),
    "dlinear": (50, 15),
    "patchtst": (30, 10),
    "timexer": (30, 10),
}


def budget_overrides(model: str) -> list[str]:
    epochs, patience = BUDGET[model]
    return [f"trainer.max_epochs={epochs}", f"callbacks.early_stopping.patience={patience}"]


def n_heads(d_model: int) -> int:
    """Head count tied to the width: 16- to 32-wide heads, as the reference configs use."""
    return 4 if d_model <= 128 else 8


# ── search spaces ────────────────────────────────────────────────────────────────────
# A (low, high) tuple is log-uniform, a list is categorical. d_ff is sampled as a multiple
# of d_model, and PatchTST's patch length and stride as one pair, so no trial is invalid.
# The learning-rate range sits above the reference 1e-4: the fast pass trained at 5e-4
# without trouble, the runs clip gradients, and ReduceLROnPlateau only ever lowers the
# rate, so a start that is too high is cheap and a start that is too low wastes the budget.
_LR = (1e-4, 3e-3)
_WIDE: dict[str, Any] = {"d_model": [64, 128, 256, 512], "d_ff_mult": [1, 2, 4]}
_NARROW: dict[str, Any] = {"d_model": [64, 128, 256], "d_ff_mult": [1, 2, 4]}  # see BUDGET
SPACES: dict[str, dict[str, Any]] = {
    "itransformer": {"lr": _LR, **_WIDE, "e_layers": [2, 3, 4]},
    "patchtst": {"lr": _LR, **_NARROW, "e_layers": [2, 3], "patch": ["16/8", "24/12", "48/24"]},
    "timexer": {"lr": _LR, **_NARROW, "e_layers": [1, 2, 3], "patch_len": [16, 24, 48]},
    "dlinear": {"lr": (1e-4, 1e-2), "moving_avg": [13, 25, 49, 97]},
}  # fmt: skip

# Trials 0 and 1 of every study: the reference learning rate and capacity, from our earlier
# greenhouse forecasting work, and the current model config, both under the shared fixed
# settings above.
_CURRENT_TF = {"lr": 5e-4, "d_model": 64, "d_ff_mult": 2, "e_layers": 2}
ANCHORS: dict[str, dict[str, dict[str, Any]]] = {
    "itransformer": {
        # d512, d_ff 512, 3 layers
        "reference": {"lr": 1e-4, "d_model": 512, "d_ff_mult": 1, "e_layers": 3},
        "current": _CURRENT_TF,
    },
    "patchtst": {
        # no earlier setting: the PatchTST paper's defaults (Nie et al., 2023)
        "reference": {"lr": 1e-4, "d_model": 128, "d_ff_mult": 2, "e_layers": 3, "patch": "16/8"},
        "current": {**_CURRENT_TF, "patch": "16/8"},
    },
    "timexer": {
        # d256, d_ff 512, 1 layer
        "reference": {"lr": 1e-4, "d_model": 256, "d_ff_mult": 2, "e_layers": 1, "patch_len": 16},
        "current": {**_CURRENT_TF, "patch_len": 16},
    },
    "dlinear": {
        "reference": {"lr": 1e-4, "moving_avg": 25},
        "current": {"lr": 1e-3, "moving_avg": 25},
    },
}


def suggest(trial, model: str) -> dict[str, Any]:
    """Sample one point of ``SPACES[model]`` through an Optuna trial."""
    params: dict[str, Any] = {}
    for name, space in SPACES[model].items():
        if isinstance(space, tuple):
            params[name] = trial.suggest_float(name, *space, log=True)
        else:
            params[name] = trial.suggest_categorical(name, space)
    return params


def param_overrides(model: str, params: dict[str, Any]) -> list[str]:
    """The Hydra overrides that set one point of the search space."""
    out = [f"model.optimizer.lr={params['lr']:.6g}"]
    if "d_model" in params:
        d = params["d_model"]
        out += [
            f"model.net.d_model={d}",
            f"model.net.d_ff={d * params['d_ff_mult']}",
            f"model.net.n_heads={n_heads(d)}",
            f"model.net.e_layers={params['e_layers']}",
            f"model.net.dropout={DROPOUT:g}",
        ]
    if "patch" in params:
        patch_len, stride = (int(x) for x in params["patch"].split("/"))
        out += [
            f"model.net.model_kwargs.patch_len={patch_len}",
            f"model.net.model_kwargs.stride={stride}",
        ]
    if "patch_len" in params:
        out.append(f"model.net.patch_len={params['patch_len']}")
    if "moving_avg" in params:
        out.append(f"model.net.moving_avg={params['moving_avg']}")
    return out


# ── trials ───────────────────────────────────────────────────────────────────────────
def experiment(model: str, arm: str = "naive", task: str = "forecast") -> str:
    """The loco experiment config of ``model`` for ``arm`` in ``task``, as the grid names it."""
    m = next(m for m in TASKS[task].models if m.key == model)
    return m.experiment(arm)


def trial_dir(model: str, number: int, root: Path = HPO_ROOT, seed: int = SEED) -> Path:
    leaf = f"t{number:03d}" if seed == SEED else f"t{number:03d}-s{seed}"
    return root / model / leaf


def root_for(smoke: bool) -> Path:
    """Smoke studies and their runs live apart from the real ones."""
    return HPO_ROOT / "smoke" if smoke else HPO_ROOT


def command(
    model: str, number: int, params: dict[str, Any], smoke: bool = False, seed: int = SEED
) -> list[str]:
    """The full ``uv run python src/train.py ...`` argv of one trial."""
    rd = trial_dir(model, number, root_for(smoke), seed).relative_to(ROOT).as_posix()
    name = f"hpo_{model}_t{number:03d}" + ("" if seed == SEED else f"_s{seed}")
    return [
        "uv", "run", "python", "src/train.py",
        f"experiment={experiment(model)}",
        f"seed={seed}",
        f"task_name={name}",
        f"hydra.run.dir={rd}",
        *PROTOCOL,
        *budget_overrides(model),
        *param_overrides(model, params),
        *(SMOKE if smoke else []),
    ]  # fmt: skip


def read_trial(rd: Path) -> dict[str, Any] | None:
    """What one finished trial says, read from its ``metrics.csv``; None if nothing to read."""
    hits = sorted(
        rd.glob("csv/version_*/metrics.csv"), key=lambda p: int(p.parent.name.split("_")[-1])
    )
    if not hits:
        return None
    df = pd.read_csv(hits[-1])
    if "val/loss" not in df or OBJECTIVE not in df:
        return None
    per_epoch = df.groupby("epoch").last()  # last non-null value of every column per epoch
    val = per_epoch["val/loss"].dropna()
    if val.empty:
        return None
    best = int(val.idxmin())
    row = per_epoch.loc[best]
    epochs = int(val.index.max()) + 1
    out: dict[str, Any] = {
        "objective": float(row[OBJECTIVE]),
        "best_epoch": best,
        "epochs": epochs,
        # still improving when it stopped: the budget, not the model, ended the run
        "best_in_last_2": best >= epochs - 2,
        "best_val_loss": float(val.min()),
    }
    train = per_epoch.get("train/loss_epoch")
    if train is not None and not train.dropna().empty:
        out["last_train_loss"] = float(train.dropna().iloc[-1])
    for t in TARGETS:
        for key in (f"val/phys/rrmse_{t}", f"val/r2/{t}"):
            if key in row and pd.notna(row[key]):
                out[key] = float(row[key])
    return out


WORKER_IDS = 100  # trial ids a worker owns: K*100 .. K*100+99
FAIL_PENALTY = 10.0  # a failed trial counts as this multiple of the worst complete value
MAX_ATTEMPTS = 2  # per wanted trial: a worker gives up after this many failures per slot


def record_path(
    model: str, smoke: bool = False, confirm: bool = False, worker: int | None = None
) -> Path:
    """One worker's study log (or the confirmation log): one JSON line per finished run."""
    if confirm:
        name = f"{model}.confirm.jsonl"
    elif worker is None:
        name = f"{model}.jsonl"
    else:
        name = f"{model}.w{worker}.jsonl"
    return root_for(smoke) / name


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def load_records(
    model: str, smoke: bool = False, confirm: bool = False, worker: int | None = None
) -> list[dict[str, Any]]:
    """The confirmation log, one worker's log, or (default) every worker's log merged."""
    if confirm or worker is not None:
        return _read_jsonl(record_path(model, smoke, confirm, worker))
    root = root_for(smoke)
    paths = [root / f"{model}.jsonl", *sorted(root.glob(f"{model}.w[0-9]*.jsonl"))]
    return [r for p in paths for r in _read_jsonl(p)]


def _append(path: Path, rec: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _distributions(model: str) -> dict[str, Any]:
    """The Optuna distributions ``suggest`` samples from, for replaying recorded trials."""
    from optuna import distributions as dist

    out: dict[str, Any] = {}
    for name, space in SPACES[model].items():
        if not isinstance(space, tuple):
            out[name] = dist.CategoricalDistribution(space)
        elif hasattr(dist, "FloatDistribution"):  # Optuna >= 3
            out[name] = dist.FloatDistribution(*space, log=True)
        else:
            out[name] = dist.LogUniformDistribution(*space)
    return out


def build_study(model: str, smoke: bool = False, worker: int | None = None):
    """An in-memory study holding every recorded complete trial of every worker.

    The pinned Optuna 2.10 cannot use SQLite with SQLAlchemy 2, and has no journal
    storage, so the JSONL logs are the persistent state and the study is rebuilt from
    them. The sampler seed moves with the log length and the worker id, so two workers
    never draw the same random startup point and a resumed job does not redraw its own.
    """
    import optuna

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    records = load_records(model, smoke)
    sampler = optuna.samplers.TPESampler(
        seed=1234 + len(records) + 1000 * (worker or 0), n_startup_trials=8
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=f"hpo_{model}")
    dists = _distributions(model)
    # A failed trial (a diverged loss, say) enters as a very bad value instead of being
    # dropped, so the sampler steers away from that corner rather than redrawing it.
    worst = [r["value"] for r in records if r["state"] == "COMPLETE"]
    penalty = FAIL_PENALTY * max(worst) if worst else FAIL_PENALTY
    for r in records:
        if r["state"] not in ("COMPLETE", "FAIL"):
            continue
        value = r["value"] if r["state"] == "COMPLETE" else penalty
        study.add_trial(
            optuna.trial.create_trial(
                params=r["params"], distributions=dists, value=value, user_attrs=r["attrs"]
            )
        )
    return study


def _anchor_name(model: str, params: dict[str, Any]) -> str | None:
    for name, anchor in ANCHORS[model].items():
        if all(params.get(k) == v for k, v in anchor.items()):
            return name
    return None


def _next_id(
    model: str, records: list[dict[str, Any]], root: Path, worker: int | None = None
) -> int:
    """First free trial id in the worker's range, after every record and directory on disk."""
    lo = WORKER_IDS * (worker or 0)
    used = [r["id"] for r in records]
    used += [int(d.name[1:]) for d in (root / model).glob("t[0-9][0-9][0-9]") if d.is_dir()]
    used = [u for u in used if lo <= u < lo + WORKER_IDS] if worker is not None else used
    return max(used, default=lo - 1) + 1


def _anchors_for(model: str, worker: int | None) -> list[dict[str, Any]]:
    """The anchors a worker seeds: a lone worker both, worker 0 reference, worker 1 current."""
    names = list(ANCHORS[model])  # reference, current
    if worker is None:
        return [ANCHORS[model][n] for n in names]
    return [ANCHORS[model][names[worker]]] if worker < len(names) else []


def run(model: str, n_trials: int, smoke: bool = False, worker: int | None = None) -> int:
    """Run trials one after another until this worker has ``n_trials`` complete ones.

    Before every trial the study is rebuilt from all workers' logs, so the sampler sees
    everything finished so far. Failed trials are logged and do not count.
    """
    root = root_for(smoke)
    root.mkdir(parents=True, exist_ok=True)
    own = load_records(model, smoke, worker=worker)
    done = sum(r["state"] == "COMPLETE" for r in own)
    todo = n_trials - done
    who = model if worker is None else f"{model} worker {worker}"
    if todo <= 0:
        print(f"{who}: {done} trials complete, nothing to do")
        return 0
    print(f"===== {who}: {done} complete, running {todo} more =====", flush=True)
    queued = [] if own else _anchors_for(model, worker)
    attempts = 0
    while todo > 0:
        if attempts >= MAX_ATTEMPTS * n_trials:
            print(f"{who}: giving up after {attempts} attempts, {todo} trials short", flush=True)
            break
        attempts += 1
        study = build_study(model, smoke, worker)
        for anchor in queued:
            study.enqueue_trial(anchor)
        queued = []
        trial = study.ask()
        params = suggest(trial, model)
        tid = _next_id(model, load_records(model, smoke), root, worker)
        rd = trial_dir(model, tid, root)
        rec: dict[str, Any] = {"id": tid, "anchor": _anchor_name(model, params), "params": params}
        t0 = time.time()
        rc = _run_one(
            f"{model}/t{tid:03d}", command(model, tid, params, smoke), rd, True, rd / "stdout.log"
        )
        rec["secs"] = round(time.time() - t0)
        res = read_trial(rd) if rc == 0 else None
        if res is None or not math.isfinite(res["objective"]):
            _append(
                record_path(model, smoke, worker=worker),
                {**rec, "state": "FAIL", "value": None, "attrs": {"exit": rc}},
            )
            print(f"  trial {tid} failed (exit {rc}); see {rd}", flush=True)
            continue
        attrs = {"id": tid, "anchor": rec["anchor"], **res}
        _append(
            record_path(model, smoke, worker=worker),
            {**rec, "state": "COMPLETE", "value": res["objective"], "attrs": attrs},
        )
        print(
            f"  trial {tid}: {OBJECTIVE} = {res['objective']:.4g} after {res['epochs']} epochs {params}",
            flush=True,
        )
        todo -= 1
    return 0 if todo == 0 else 1


# ── confirmation seeds ───────────────────────────────────────────────────────────────
def confirm_items(
    model: str, top: int, seeds: tuple[int, ...], smoke: bool = False
) -> list[tuple[dict[str, Any], int]]:
    """The (trial record, seed) pairs the confirmation still owes for the ``top`` trials."""
    df = trials_frame(load_records(model, smoke))
    if df.empty:
        return []
    by_id = {r["id"]: r for r in load_records(model, smoke) if r["state"] == "COMPLETE"}
    have = {(r["id"], r["seed"]) for r in load_records(model, smoke, confirm=True)}
    out = []
    for tid in df["trial"].head(top):
        for seed in seeds:
            if (int(tid), seed) not in have:
                out.append((by_id[int(tid)], seed))
    return out


def confirm(
    model: str, top: int, seeds: tuple[int, ...], smoke: bool = False, jobs: int | None = None
) -> int:
    """Rerun the ``top`` trials with more seeds, so ``freeze`` can take the best mean."""
    todo = confirm_items(model, top, seeds, smoke)
    if not todo:
        print(f"{model}: confirmation complete for the top {top}")
        return 0
    root = root_for(smoke)
    items = []
    for rec, seed in todo:
        rd = trial_dir(model, rec["id"], root, seed)
        name = f"{model}/t{rec['id']:03d}-s{seed}"
        items.append((name, command(model, rec["id"], rec["params"], smoke, seed), rd))
    n_jobs = jobs or max(len(visible_gpus()), 1)
    failed = set(_run_many(items, jobs=n_jobs, purge_ckpt=True, log_dir=root / "confirm-stdout"))
    for (rec, seed), (name, _, rd) in zip(todo, items, strict=True):
        res = read_trial(rd) if name not in failed else None
        ok = res is not None and math.isfinite(res["objective"])
        _append(
            record_path(model, smoke, confirm=True),
            {
                "id": rec["id"],
                "seed": seed,
                "params": rec["params"],
                "state": "COMPLETE" if ok else "FAIL",
                "value": res["objective"] if ok else None,
                "attrs": res if ok else {},
            },
        )
    return 1 if failed else 0


def confirmation_frame(model: str, smoke: bool = False) -> pd.DataFrame:
    """Per confirmed trial: the objective per seed, its mean and sd, sorted by the mean."""
    main = {r["id"]: r for r in load_records(model, smoke) if r["state"] == "COMPLETE"}
    extra = [r for r in load_records(model, smoke, confirm=True) if r["state"] == "COMPLETE"]
    if not extra:
        return pd.DataFrame()
    rows = []
    for tid in sorted({r["id"] for r in extra}):
        values = {SEED: main[tid]["value"]} if tid in main else {}
        values |= {r["seed"]: r["value"] for r in extra if r["id"] == tid}
        s = pd.Series(values)
        rows.append(
            {
                "trial": tid,
                "n_seeds": len(s),
                "mean": s.mean(),
                "sd": s.std() if len(s) > 1 else float("nan"),
                **{f"s{k}": v for k, v in sorted(values.items())},
                **main[tid]["params"],
            }
        )
    return pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)


# ── report / freeze ──────────────────────────────────────────────────────────────────
def trials_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per complete trial, sorted by the objective."""
    rows = [
        {"trial": r["id"], OBJECTIVE: r["value"], **r["params"], **r["attrs"]}
        for r in records
        if r["state"] == "COMPLETE"
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(OBJECTIVE).reset_index(drop=True) if not df.empty else df


def _table(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format="{:.4g}".format)


def report(model: str, top: int = 5, smoke: bool = False) -> str:
    import optuna

    records = load_records(model, smoke)
    states = pd.Series([r["state"] for r in records]).value_counts().to_dict()
    df = trials_frame(records)
    lines = [f"# {model}: {len(records)} trials {states}", ""]
    if df.empty:
        return "\n".join([*lines, "no finished trials"])
    cols = ["trial", OBJECTIVE, *SPACES[model], "epochs", "best_epoch", "best_in_last_2"]
    cols += [c for c in df.columns if c.startswith("val/phys/rrmse_") and c != OBJECTIVE]
    cols = [c for c in cols if c in df.columns]
    lines += [f"## top {top}", _table(df[cols].head(top)), ""]
    anchors = df[df["anchor"].notna()] if "anchor" in df else df.iloc[0:0]
    if not anchors.empty:
        lines += ["## anchors (reference, current config)", _table(anchors[["anchor", *cols]]), ""]
    capped = int(df["best_in_last_2"].sum()) if "best_in_last_2" in df else 0
    lines.append(
        f"best epoch in the last 2: {capped}/{len(df)} trials (still improving at the stop)"
    )
    conf = confirmation_frame(model, smoke)
    if not conf.empty:
        lines += [
            "",
            "## confirmation (mean over seeds; freeze takes the best mean)",
            _table(conf),
        ]
    if len(df) >= 4:
        try:
            # fANOVA, Optuna's default, breaks under the installed scikit-learn
            evaluator = optuna.importance.MeanDecreaseImpurityImportanceEvaluator(seed=0)
            imp = optuna.importance.get_param_importances(
                build_study(model, smoke), evaluator=evaluator
            )
            lines += ["", "## importances", *(f"- {k}: {v:.2f}" for k, v in imp.items())]
        except Exception as e:  # importances are a nice-to-have
            lines.append(f"(importances unavailable: {e})")
    return "\n".join(lines)


def freeze(
    model: str, trial: int | None = None, out_dir: Path = FROZEN_DIR, smoke: bool = False
) -> Path:
    """Write the chosen trial as ``configs/hpo/<model>.yaml``.

    The choice is ``trial`` if given; else the best mean over seeds among the confirmed
    trials; else the best single-seed trial of the study.
    """
    df = trials_frame(load_records(model, smoke))
    if df.empty:
        raise SystemExit(f"{model}: no finished trials to freeze")
    conf = confirmation_frame(model, smoke)
    if trial is not None:
        chosen, how = int(trial), "named on the command line"
    elif not conf.empty:
        chosen, how = (
            int(conf.iloc[0]["trial"]),
            f"best mean over {int(conf.iloc[0]['n_seeds'])} seeds",
        )
    else:
        chosen, how = int(df.iloc[0]["trial"]), "best single-seed trial (not confirmed)"
    row = df[df["trial"] == chosen].iloc[0]
    params = {
        k: (v.item() if hasattr(v, "item") else v) for k, v in row.items() if k in SPACES[model]
    }
    doc: dict[str, Any] = {
        "model": model,
        "trial": chosen,
        "chosen_by": how,
        "objective": {OBJECTIVE: float(row[OBJECTIVE])},
        "n_trials": len(df),
    }
    if not conf.empty and chosen in set(conf["trial"]):
        c = conf[conf["trial"] == chosen].iloc[0]
        doc["seeds"] = {
            int(k[1:]): float(v) for k, v in c.items() if k.startswith("s") and k[1:].isdigit()
        }
        doc["mean"] = float(c["mean"])
        doc["sd"] = None if pd.isna(c["sd"]) else float(c["sd"])
    doc |= {
        "params": params,
        # Append both lists to every arm's command; protocol first, then the model keys.
        "protocol": [*PROTOCOL, *budget_overrides(model)],
        "overrides": param_overrides(model, params),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model}.yaml"
    header = f"# Frozen by scripts/hpo.py freeze: {model}, trial {chosen} of {len(df)}, {how}.\n"
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


# ── test run of a frozen config ──────────────────────────────────────────────────────
TEST_BUDGET = (50, 15)  # what the RQ grid will use for every backbone
TEST_METRICS = [f"test/phys/rrmse_{t}" for t in TARGETS] + [f"test/r2/{t}" for t in TARGETS]


def load_frozen(model: str, frozen_dir: Path = FROZEN_DIR) -> dict[str, Any]:
    return yaml.safe_load((frozen_dir / f"{model}.yaml").read_text(encoding="utf-8"))


def frozen_test_command(model: str, seed: int, frozen_dir: Path = FROZEN_DIR) -> list[str]:
    """Train the frozen config once more, with the test step on, for one seed.

    The search ran without checkpoints and without the test split (choose on validation,
    touch test once). This run keeps the best-``val/loss`` checkpoint, tests it, and uses
    the RQ budget (``TEST_BUDGET``) for every backbone.
    """
    doc = load_frozen(model, frozen_dir)
    drop = ("test=", "callbacks.model_checkpoint=", "++trainer.enable_checkpointing=",
            "trainer.max_epochs=", "callbacks.early_stopping.patience=")  # fmt: skip
    protocol = [o for o in doc["protocol"] if not o.startswith(drop)]
    rd = (HPO_ROOT / "test" / model / f"s{seed}").relative_to(ROOT).as_posix()
    epochs, patience = TEST_BUDGET
    return [
        "uv", "run", "python", "src/train.py",
        f"experiment={experiment(model)}",
        f"seed={seed}",
        f"task_name=hpo_test_{model}_s{seed}",
        f"hydra.run.dir={rd}",
        *protocol,
        f"trainer.max_epochs={epochs}",
        f"callbacks.early_stopping.patience={patience}",
        "callbacks.model_checkpoint.save_last=false",
        "test=true",
        *doc["overrides"],
    ]  # fmt: skip


def run_test(model: str, seeds: tuple[int, ...], jobs: int | None = None) -> int:
    items = [
        (f"hpo_test_{model}_s{seed}", frozen_test_command(model, seed), HPO_ROOT / "test" / model / f"s{seed}")
        for seed in seeds
    ]  # fmt: skip
    n_jobs = jobs or max(len(visible_gpus()), 1)
    failed = _run_many(items, jobs=n_jobs, purge_ckpt=True, log_dir=HPO_ROOT / "test" / "stdout")
    return 1 if failed else 0


def frozen_test_report(models: tuple[str, ...] = MODELS) -> str:
    """Test metrics of the frozen configs, mean and sd over the seeds found on disk."""
    rows = []
    for model in models:
        for rd in sorted((HPO_ROOT / "test" / model).glob("s[0-9]*")):
            hits = sorted(rd.glob("csv/version_*/metrics.csv"))
            if not hits:
                continue
            df = pd.read_csv(hits[-1])
            tested = df.dropna(subset=["test/phys/rrmse_tAir"])
            if tested.empty:
                continue
            row = {"model": model, "seed": int(rd.name[1:]), "epochs": int(df["epoch"].max()) + 1}
            row |= {m: float(tested.iloc[-1][m]) for m in TEST_METRICS if m in tested}
            rows.append(row)
    if not rows:
        return "no finished test runs under logs/hpo/test"
    df = pd.DataFrame(rows)
    agg = df.groupby("model").agg(
        n=("seed", "count"),
        **{m.split("/")[-1]: (m, "mean") for m in TEST_METRICS if m in df},
        rrmse_tAir_sd=("test/phys/rrmse_tAir", "std"),
        epochs=("epochs", "mean"),
    )
    return (
        "## per run\n"
        + _table(df)
        + "\n\n## mean over seeds\n"
        + agg.to_string(float_format="{:.3f}".format)
    )


# ── experiment configs for the grid ──────────────────────────────────────────────────
EXPERIMENT_DIR = ROOT / "configs" / "experiment" / "optimized"
# The forecast backbones of the RQ1 grid: the tuned four plus the two absorbable controls,
# which take the protocol but keep their own capacity (they are not tuned).
EXPERIMENT_MODELS: tuple[str, ...] = (*MODELS, "gru", "linear")
# Per task, the backbones that get an optimized experiment. Yield and imputation were not
# tuned on their own: they take the forecast protocol and the forecast backbone settings as
# they are (user, 2026-10-23). Imputation has no TimeXer, GRU or Linear imputer.
EXPERIMENT_TASKS: dict[str, tuple[str, ...]] = {
    "forecast": EXPERIMENT_MODELS,
    "yield": EXPERIMENT_MODELS,
    "imputation": ("dlinear", "itransformer", "patchtst"),
}


def _nest(overrides: list[str]) -> dict[str, Any]:
    """``a.b.c=v`` overrides as a nested dict, values typed by YAML."""
    out: dict[str, Any] = {}
    for ov in overrides:
        key, _, value = ov.partition("=")
        node = out
        *path, leaf = key.split(".")
        for part in path:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return out


def experiment_text(
    model: str, arm: str, frozen_dir: Path = FROZEN_DIR, task: str = "forecast"
) -> str:
    """One ``configs/experiment/optimized/<task>_<model>_<arm>.yaml``."""
    loco = experiment(model, arm, task)
    name = "optimized/" + loco.removeprefix("loco_")
    lines = [
        "# @package _global_",
        "",
        f"# {name}: the {loco} cell under the tuned protocol",
        f"# (configs/experiment/base/optimized_{task}.yaml).",
    ]
    if task != "forecast":
        lines.append(
            f"# The {task} task was not tuned on its own: the forecast search's backbone settings"
            " are carried over."
        )
    body: dict[str, Any] = {}
    if model in MODELS:
        doc = load_frozen(model, frozen_dir)
        seeds = doc.get("seeds", {})
        values = list(seeds.values()) or [doc["objective"][OBJECTIVE]]
        lines += [
            f"# Backbone settings from configs/hpo/{model}.yaml: trial {doc['trial']} of "
            f"{doc['n_trials']}, {doc['chosen_by']}",
            f"# (validation RRMSE tAir {', '.join(f'{v:.3f}' for v in values)}, seeds {list(seeds) or [1]}).",
            "# Generated by `scripts/hpo.py emit-experiments`; edit the frozen file, not this one.",
        ]
        body = _nest(doc["overrides"])
    else:
        lines += [
            "# Not tuned: an absorbable control (its six cells must not differ), so it keeps",
            "# its own capacity and learning rate and takes the shared protocol only.",
            "# Generated by `scripts/hpo.py emit-experiments`.",
        ]
    lines += [
        "",
        "defaults:",
        f"  - /experiment/{loco}",
        f"  - /experiment/base/optimized_{task}",
        "  - _self_",
        "",
        f"task_name: {name.replace('/', '_')}",
    ]
    if body:
        lines += ["", yaml.safe_dump(body, sort_keys=False).rstrip()]
    return "\n".join(lines) + "\n"


def emit_experiments(
    out_dir: Path = EXPERIMENT_DIR,
    frozen_dir: Path = FROZEN_DIR,
    tasks: tuple[str, ...] = tuple(EXPERIMENT_TASKS),
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for task in tasks:
        for model in EXPERIMENT_TASKS[task]:
            for arm in ("naive", "cgo"):
                path = out_dir / f"{task}_{model}_{arm}.yaml"
                path.write_text(experiment_text(model, arm, frozen_dir, task), encoding="utf-8")
                written.append(path)
    return written


# ── cli ──────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in (
        "plan",
        "run",
        "confirm",
        "report",
        "freeze",
        "test",
        "test-report",
        "emit-experiments",
    ):
        sp = sub.add_parser(name)
        if name == "emit-experiments":
            continue
        if name == "test-report":
            sp.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
            continue
        sp.add_argument("--model", required=True, choices=MODELS)
        if name == "test":
            sp.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
            sp.add_argument("--jobs", type=int, default=None)
            continue
        if name == "plan":
            sp.add_argument("--anchor", default="reference", choices=("reference", "current"))
        else:
            sp.add_argument(
                "--smoke",
                action="store_true",
                help="one site, one CPU epoch, tiny data; own study",
            )
        if name == "confirm":
            sp.add_argument(
                "--jobs", type=int, default=None, help="concurrent runs (default: one per GPU)"
            )
        if name == "run":
            sp.add_argument(
                "--n-trials", type=int, default=16, help="complete trials this worker reaches"
            )
            sp.add_argument(
                "--worker", type=int, default=None, help="worker id when several share a study"
            )
        if name == "confirm":
            sp.add_argument("--top", type=int, default=3, help="trials to rerun, best first")
            sp.add_argument("--seeds", type=int, nargs="+", default=list(CONFIRM_SEEDS))
        if name == "report":
            sp.add_argument("--top", type=int, default=5)
        if name == "freeze":
            sp.add_argument(
                "--trial", type=int, default=None, help="freeze this trial instead of the best"
            )
    args = p.parse_args(argv)

    if args.cmd == "plan":
        # quoted: the scheduler override's braces would brace-expand in a shell
        print(shlex.join(command(args.model, 0, ANCHORS[args.model][args.anchor])))
        return 0
    if args.cmd == "run":
        return run(args.model, args.n_trials, smoke=args.smoke, worker=args.worker)
    if args.cmd == "confirm":
        return confirm(args.model, args.top, tuple(args.seeds), smoke=args.smoke, jobs=args.jobs)
    if args.cmd == "report":
        print(report(args.model, args.top, smoke=args.smoke))
        return 0
    if args.cmd == "test":
        return run_test(args.model, tuple(args.seeds), jobs=args.jobs)
    if args.cmd == "test-report":
        print(frozen_test_report(tuple(args.models)))
        return 0
    if args.cmd == "emit-experiments":
        for path in emit_experiments():
            print(f"wrote {path.relative_to(ROOT)}")
        return 0
    out_dir = root_for(True) / "frozen" if args.smoke else FROZEN_DIR
    print(f"wrote {freeze(args.model, args.trial, out_dir=out_dir, smoke=args.smoke)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
