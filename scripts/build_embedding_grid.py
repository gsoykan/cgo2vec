"""Build the Stage B embedding variants the downstream grid's ``cgo`` arm reads.

The eight variants in ``grid.VARIANTS`` are two graphs (CGO alone, CGO with its
owl:imports merged) x four walk settings (baseline, label/comment filter, window 6,
rdf:type strip). Each is one ``src/build_embeddings.py`` run with overrides on
``configs/embeddings/rdf2vec.yaml``, written to
``data/artifacts/embeddings/rdf2vec/grid-<variant>-s<seed>/`` so a downstream run can
select it with ``model.net.conditioner.lookup.version=grid-<variant>-s<seed>``.

    uv run python scripts/build_embedding_grid.py --dry-run
    uv run python scripts/build_embedding_grid.py                     # 8 builds at seed 42
    uv run python scripts/build_embedding_grid.py --noise-seeds 1 2   # + reference at 2 more seeds
    uv run python scripts/build_embedding_grid.py --variants imports-base plain-base

Needs the pyRDF2Vec sidecar (envs/pyrdf2vec) and, for the ``imports-*`` variants,
``data/cgo/imports/`` from ``scripts/get_cgo.py``. Each variant is skipped when its
``vectors.npy`` and ``entity_ids.json`` already exist, unless ``--force``.

pyRDF2Vec's walk extraction is not bit-reproducible under a fixed seed (Report 3,
section 5), which is why the reference variant can be rebuilt at extra seeds: that
spread is the Stage B noise floor the variant ablation is read against.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid import (
    ALL_VARIANT_KEYS,
    EMB_SEED,
    REFERENCE,
    ROOT,
    VARIANT_KEYS,
    embedding_version,
    variant_lookup,
)

EMBEDDINGS_DIR = ROOT / "data" / "artifacts" / "embeddings" / "rdf2vec"
IMPORTS_DIR = ROOT / "data" / "cgo" / "imports"

_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_LABEL_FILTER = f'embeddings.params.skip_predicates=["{_RDFS}label","{_RDFS}comment"]'
_TYPE_STRIP = f'embeddings.params.skip_predicates=["{_RDF}type"]'
_PLAIN = "embeddings.imports=[]"

# Variant key -> the overrides on configs/embeddings/rdf2vec.yaml that produce it.
# "imports-*" keeps the config's default imports list (sosa, ssn, dul).
VARIANT_OVERRIDES: dict[str, list[str]] = {
    "plain-base": [_PLAIN],
    "plain-filter": [_PLAIN, _LABEL_FILTER],
    "plain-w6": [_PLAIN, "embeddings.params.window=6"],
    "plain-notype": [_PLAIN, _TYPE_STRIP],
    "imports-base": [],
    "imports-filter": [_LABEL_FILTER],
    "imports-w6": ["embeddings.params.window=6"],
    "imports-notype": [_TYPE_STRIP],
    # OWL2Vec* on the reference graph; the owl2vec config already merges the imports.
    "owl2vec-base": [],
    # Not a build: it reads the rdf2vec and owl2vec reference tables side by side.
    "both-concat": [],
}
assert set(VARIANT_OVERRIDES) == set(ALL_VARIANT_KEYS), (
    "grid variants and VARIANT_OVERRIDES disagree"
)


def output_dirs(variant: str, seed: int) -> list[Path]:
    """Where the variant's table(s) live: one directory per Stage B method it reads."""
    methods, _, _ = variant_lookup(variant)
    return [EMBEDDINGS_DIR.parent / m / embedding_version(variant, seed) for m in methods]


def output_dir(variant: str, seed: int) -> Path:
    """The directory a buildable (single-method) variant writes."""
    return output_dirs(variant, seed)[0]


def buildable(variant: str) -> bool:
    """Whether the variant is one Stage B run (a concat variant is two existing tables)."""
    return len(variant_lookup(variant)[0]) == 1


def exists(variant: str, seed: int = EMB_SEED) -> bool:
    """Whether every table the variant reads has the two files the lookup needs."""
    return all(
        (d / "vectors.npy").is_file() and (d / "entity_ids.json").is_file()
        for d in output_dirs(variant, seed)
    )


def command(variant: str, seed: int) -> list[str]:
    """The ``build_embeddings.py`` argv for one variant at one seed."""
    if not buildable(variant):
        raise ValueError(f"{variant} is not built; build the tables it reads instead")
    method = variant_lookup(variant)[0][0]
    out = f"${{paths.data_dir}}/artifacts/embeddings/{method}/" + embedding_version(variant, seed)
    argv = [
        "uv",
        "run",
        "python",
        "src/build_embeddings.py",
        f"embeddings={method}",
        f"seed={seed}",
        f"task_name=build_{method}_{embedding_version(variant, seed)}",
        f"embeddings.output_dir={out}",
        *VARIANT_OVERRIDES[variant],
    ]
    if method == "owl2vec":
        argv.append(f"embeddings.cache_dir={out}/_cache")
    return argv


def plan(variants: list[str], seeds: list[int], noise_seeds: list[int]) -> list[tuple[str, int]]:
    """(variant, seed) pairs: every variant at every seed, the reference at the noise seeds."""
    cells = [(v, s) for s in seeds for v in variants]
    cells += [(REFERENCE, s) for s in noise_seeds if REFERENCE in variants or not variants]
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variants", nargs="+", default=VARIANT_KEYS, choices=ALL_VARIANT_KEYS)
    ap.add_argument(
        "--seeds", nargs="+", type=int, default=[EMB_SEED], help="Stage B seeds for every variant"
    )
    ap.add_argument(
        "--noise-seeds",
        nargs="*",
        type=int,
        default=[],
        help="extra seeds for the reference variant only (the Stage B noise floor)",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the commands, build nothing")
    ap.add_argument("--force", action="store_true", help="rebuild variants that already exist")
    args = ap.parse_args()

    cells = plan(args.variants, args.seeds, args.noise_seeds)
    needs_imports = any(variant_lookup(v)[2].startswith("imports-") for v, _ in cells)
    if needs_imports and not args.dry_run and not IMPORTS_DIR.is_dir():
        print(
            f"missing {IMPORTS_DIR}: run  uv run python scripts/get_cgo.py  first", file=sys.stderr
        )
        return 2

    failed, t0 = [], time.time()
    for i, (variant, seed) in enumerate(cells, 1):
        if not buildable(variant):
            state = "present" if exists(variant, seed) else "MISSING"
            print(
                f"[{i:2d}/{len(cells)}] {variant}: reads existing tables, nothing to build ({state})"
            )
            continue
        cmd = command(variant, seed)
        if args.dry_run:
            print(" ".join(cmd))
            continue
        if exists(variant, seed) and not args.force:
            print(f"[{i:2d}/{len(cells)}] {embedding_version(variant, seed)}: exists, skipping")
            continue
        print(
            f"\n===== [{i:2d}/{len(cells)}] {embedding_version(variant, seed)} =====", flush=True
        )
        started = time.time()
        r = subprocess.run(cmd, cwd=ROOT)  # noqa: S603
        print(f"  exit {r.returncode} in {time.time() - started:.0f}s", flush=True)
        if r.returncode != 0 or not exists(variant, seed):
            failed.append(embedding_version(variant, seed))

    if args.dry_run:
        return 0
    print(
        f"\n===== {len(cells) - len(failed)}/{len(cells)} variants built in {(time.time() - t0) / 60:.1f} min ====="
    )
    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
