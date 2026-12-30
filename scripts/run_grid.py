"""Drive the downstream grid: run cells locally, or emit a job list for SLURM.

The grid itself is imported from ``grid.py`` (one definition shared with the collector).
Every cell is one ``uv run python src/train.py`` call; completed cells (a run dir whose
csv logger reached ``test/loss``) are skipped unless ``--force``.

Local::

    uv run python scripts/run_grid.py --prefix smoke --smoke --seeds 1 --holdouts ams \\
        --variants reference --tasks forecast --models linear,gru --jobs 2
    uv run python scripts/run_grid.py --prefix dg3 --dry-run

Cluster (SLURM)::

    uv run python scripts/run_grid.py --preset main5 --emit jobs/main5.txt   # naive vs cgo, 5 seeds
    # submit a job array in which each task runs lines [START, START+COUNT) of the file:
    uv run python scripts/run_grid.py --from jobs/main5.txt --start 40 --count 4 --jobs 4
    uv run python scripts/collect_grid.py --prefix main5 --expected jobs/main5.json

``--preset`` (``grid.PRESETS``: smoke, main5, main, full) fills the filters; any filter
given explicitly overrides the preset's, so ``--preset main5 --tasks forecast`` works. Without
``--prefix`` the preset name is the log prefix.

``--emit`` writes one line per job, ``<task_name>\\t<override> <override> ...``, plus a
``.json`` twin the collector uses for its completeness check, and refuses to emit any
conditioned cell whose Stage B variant is missing on disk (``build_embedding_grid.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_embedding_grid as beg
from grid import (
    ARMS,
    LOCATIONS,
    PRESET_EXPERIMENTS,
    PRESET_EXTRA,
    PRESETS,
    ROOT,
    TASKS,
    VARIANT_KEYS,
    count,
    parse_task_name,
    plan,
    referenced_variants,
)

FILTER_KEYS = ("tasks", "models", "arms", "variants", "seeds", "holdouts", "sites", "train_limits")


def _filters(args) -> dict:
    """``plan()`` kwargs: the preset's filters, each overridden by an explicit flag."""
    out = dict(PRESETS[args.preset]) if args.preset else {}
    for k in FILTER_KEYS:
        v = getattr(args, k)
        if v is not None:
            out[k] = v
    return out


def visible_gpus() -> list[str]:
    """GPU ids this process may use: ``CUDA_VISIBLE_DEVICES`` if set, else ``nvidia-smi``."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip()]
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    try:
        out = subprocess.run([smi, "-L"], capture_output=True, text=True, check=True)  # noqa: S603
    except (OSError, subprocess.CalledProcessError):
        return []
    return [str(i) for i, ln in enumerate(out.stdout.splitlines()) if ln.startswith("GPU ")]


def shard(items: list, spec: str | None) -> list:
    """Keep every N-th item from offset K for ``spec`` = ``"K/N"`` (K in 0..N-1)."""
    if not spec:
        return items
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"--shard {spec}: need 0 <= K < N")
    return items[k::n]


def _run_one(
    task_name: str,
    cmd: list[str],
    run_dir: Path | None,
    purge_ckpt: bool,
    log_to: Path | None,
    gpu: str | None = None,
) -> int:
    """Run one training subprocess, pinned to ``gpu`` when given; returns its exit code."""
    started = time.time()
    env = None if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    if log_to is not None:
        log_to.parent.mkdir(parents=True, exist_ok=True)
        with open(log_to, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)  # noqa: S603
    else:
        r = subprocess.run(cmd, cwd=ROOT, env=env)  # noqa: S603
    secs = time.time() - started
    print(f"  {task_name}: exit {r.returncode} in {secs:.0f}s", flush=True)
    if r.returncode == 0 and purge_ckpt and run_dir is not None:
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    return r.returncode


def _run_many(
    items: list[tuple[str, list[str], Path | None]],
    jobs: int,
    purge_ckpt: bool,
    log_dir: Path | None,
) -> list[str]:
    """Run ``(task_name, cmd, run_dir)`` items with up to ``jobs`` concurrent subprocesses.

    On a multi-GPU machine every run is pinned to one GPU: ``jobs`` slots are dealt to the
    visible GPUs round-robin and a run holds its slot until it exits, so ``--jobs 8`` on
    two GPUs keeps four runs on each, however unevenly the runs finish.
    """
    failed: list[str] = []
    t0 = time.time()
    gpus = visible_gpus()
    slots: queue.Queue[str | None] = queue.Queue()
    for i in range(max(jobs, 1)):
        slots.put(gpus[i % len(gpus)] if len(gpus) > 1 else None)
    where = f" over GPUs {','.join(gpus)}" if len(gpus) > 1 else ""
    print(f"===== {len(items)} runs, {jobs} at a time{where} =====", flush=True)

    def go(item):
        name, cmd, run_dir = item
        log_to = (log_dir / f"{name}.log") if log_dir else None
        gpu = slots.get()
        try:
            return name, _run_one(name, cmd, run_dir, purge_ckpt, log_to, gpu)
        finally:
            slots.put(gpu)

    if jobs <= 1:
        results = [go(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(go, items))
    failed = [name for name, rc in results if rc != 0]
    print(
        f"\n===== {len(items) - len(failed)}/{len(items)} runs finished in {(time.time() - t0) / 60:.1f} min ====="
    )
    if failed:
        print("failed: " + ", ".join(failed))
    return failed


def _read_jobfile(
    path: Path, start: int, count: int | None
) -> list[tuple[str, list[str], Path | None]]:
    """Lines ``[start, start+count)`` of an emitted job list, as run items."""
    lines = [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunk = lines[start:] if count is None else lines[start : start + count]
    items = []
    for ln in chunk:
        name, _, rest = ln.partition("\t")
        overrides = shlex.split(rest)
        run_dir = None
        for ov in overrides:
            if ov.startswith("hydra.run.dir="):
                run_dir = ROOT / ov.split("=", 1)[1]
        items.append((name, ["uv", "run", "python", "src/train.py", *overrides], run_dir))
    return items


def build_parser() -> argparse.ArgumentParser:
    """The CLI; separate so tests can parse flag combinations."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--prefix", help="log prefix: logs/grid/<prefix>/... (default: the preset name, else dg3)"
    )
    g = ap.add_argument_group("grid filters (comma lists)")
    g.add_argument(
        "--preset",
        choices=list(PRESETS),
        help="named filter set (see grid.PRESETS); explicit filters below override it",
    )
    g.add_argument("--tasks", help=f"default all: {','.join(TASKS)}")
    g.add_argument("--models", help="default every backbone of each task")
    g.add_argument("--arms", help=f"default all: {','.join(ARMS)}")
    g.add_argument(
        "--variants", help=f"all (default) | reference | keys from {','.join(VARIANT_KEYS)}"
    )
    g.add_argument("--seeds", help="e.g. 1-20 or 1,2,5 (default 1-20; never 0)")
    g.add_argument(
        "--holdouts", help=f"default all 15: {','.join(LOCATIONS)}; 'none' = pooled split"
    )
    g.add_argument("--sites", help="'+'-joined location codes to load (default: all)")
    g.add_argument(
        "--train-limits",
        dest="train_limits",
        type=lambda v: [float(x) for x in v.split(",") if x],
        help="comma list of train-window fractions, e.g. 0.1,0.33 (default: all windows)",
    )
    m = ap.add_argument_group("mode")
    m.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    m.add_argument("--emit", metavar="JOBS.TXT", help="write the job list for SLURM and stop")
    m.add_argument(
        "--from", dest="from_file", metavar="JOBS.TXT", help="run lines of an emitted job list"
    )
    m.add_argument("--start", type=int, default=0, help="first line of --from to run")
    m.add_argument("--count", type=int, default=None, help="how many lines of --from to run")
    m.add_argument(
        "--shard",
        metavar="K/N",
        help="with --from: run every N-th line from line K (one shard per machine, K = 0..N-1)",
    )
    r = ap.add_argument_group("running")
    r.add_argument("--jobs", type=int, default=1, help="concurrent training subprocesses")
    r.add_argument("--force", action="store_true", help="also run cells that are already done")
    r.add_argument(
        "--extra",
        metavar="'k=v k=v'",
        help="Hydra overrides appended to every planned command (e.g. 'data.stride=24 "
        "trainer.max_epochs=15'); baked into --emit so shards agree. Use a new --prefix "
        "when changing it: runs under one prefix must share it.",
    )
    r.add_argument(
        "--smoke",
        action="store_true",
        help="single-location plumbing check: trainer=cpu, 1 epoch, ams CSV only",
    )
    r.add_argument(
        "--purge-ckpt",
        action="store_true",
        help="delete <run>/checkpoints after a successful test",
    )
    r.add_argument(
        "--log-dir",
        help="write each run's stdout to <log-dir>/<task_name>.log instead of the terminal",
    )
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.prefix is None:
        args.prefix = args.preset or "dg3"

    log_dir = Path(args.log_dir) if args.log_dir else None

    # Cluster mode: run a slice of an emitted file; the file already carries every override.
    if args.from_file:
        items = shard(_read_jobfile(Path(args.from_file), args.start, args.count), args.shard)
        if not args.force:
            kept = []
            for name, cmd, run_dir in items:
                try:
                    prefix, job = parse_task_name(name)
                    if job.is_done(prefix):
                        print(f"  {name}: done, skipping")
                        continue
                except ValueError:
                    pass
                kept.append((name, cmd, run_dir))
            items = kept
        if args.dry_run:
            for _, cmd, _ in items:
                print(" ".join(cmd))
            return 0
        failed = _run_many(items, args.jobs, args.purge_ckpt, log_dir)
        return 1 if failed else 0

    jobs = plan(**_filters(args))
    # A preset's own overrides first, then the command line's (later wins in Hydra).
    extra = list(PRESET_EXTRA.get(args.preset or "", [])) + shlex.split(args.extra or "")
    exp_set = PRESET_EXPERIMENTS.get(args.preset or "", "loco")
    print(f"planned {len(jobs)} runs under prefix {args.prefix!r}")
    for task, arms in count(jobs).items():
        print(f"  {task:<11}", "  ".join(f"{a}={n}" for a, n in arms.items()))
    if not args.force:
        todo = [j for j in jobs if not j.is_done(args.prefix)]
        if len(todo) != len(jobs):
            print(f"  {len(jobs) - len(todo)} already done, {len(todo)} to run")
        jobs = todo

    # A conditioned cell reads a Stage B variant from disk; fail now, not 2 000 jobs in.
    missing = sorted(v for v in referenced_variants(jobs) if not beg.exists(v))
    if missing and not args.dry_run:
        print("missing Stage B variants on disk: " + ", ".join(missing), file=sys.stderr)
        print("build them with:  uv run python scripts/build_embedding_grid.py", file=sys.stderr)
        return 2

    if args.dry_run:
        for j in jobs:
            print(" ".join(j.command(args.prefix, args.smoke, experiment_set=exp_set) + extra))
        return 0

    if args.emit:
        out = Path(args.emit)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            for j in jobs:
                fh.write(
                    j.task_name(args.prefix)
                    + "\t"
                    + " ".join(
                        j.overrides(args.prefix, args.smoke, experiment_set=exp_set) + extra
                    )
                    + "\n"
                )
        meta = {
            "prefix": args.prefix,
            "preset": args.preset,
            "smoke": args.smoke,
            "filters": _filters(args),
            "extra": extra,
            "experiment_set": exp_set,
            "jobs": [j.to_dict() for j in jobs],
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"wrote {len(jobs)} jobs to {out} (+ {out.with_suffix('.json').name})")
        return 0

    items = [
        (
            j.task_name(args.prefix),
            j.command(args.prefix, args.smoke, experiment_set=exp_set) + extra,
            j.run_dir(args.prefix),
        )
        for j in jobs
    ]
    failed = _run_many(items, args.jobs, args.purge_ckpt, log_dir)
    if not failed:
        print(f"collect with:  uv run python scripts/collect_grid.py --prefix {args.prefix}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
