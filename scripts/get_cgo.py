"""Fetch the Common Greenhouse Ontology (CGO) and the imports Stage B merges.

Downloads the current stable CGO v2.4 Turtle file from the DDINGS GitLab repo so
Stage A (``src/build_ontology.py``) has its input, plus the three ontologies CGO
imports that Stage B merges into its walk graph (see ``imports`` in
``configs/embeddings/*.yaml`` for why these three and not the other four).
Idempotent: skips existing files unless ``--force`` is given.

Run::

    uv run python scripts/get_cgo.py
    uv run python scripts/get_cgo.py --force
    uv run python scripts/get_cgo.py --skip-imports
"""

import argparse
import urllib.request
from pathlib import Path

CGO_URL = (
    "https://gitlab.com/ddings/common-greenhouse-ontology/-/raw/main/"
    "Ontologies/CGO-v2.4-current-stable-version.ttl"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "data" / "cgo" / "cgo.ttl"

# The subset of CGO's owl:imports that Stage B merges. Names match the paths in
# configs/embeddings/*.yaml; the extension picks the rdflib parser.
IMPORTS = {
    "sosa.ttl": "https://www.w3.org/ns/sosa/sosa",
    "ssn.ttl": "https://www.w3.org/ns/ssn/ssn",
    "dul.owl": "http://www.ease-crc.org/ont/DUL.owl",
}
IMPORT_DIR = DEST.parent / "imports"


def main() -> None:
    """Download CGO v2.4 to ``data/cgo/cgo.ttl`` (unless it already exists)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--url", default=CGO_URL, help="source URL")
    parser.add_argument("--dest", type=Path, default=DEST, help="destination path")
    parser.add_argument("--skip-imports", action="store_true", help="fetch only cgo.ttl")
    args = parser.parse_args()

    fetch(args.url, args.dest, args.force)
    if not args.skip_imports:
        for name, url in IMPORTS.items():
            fetch(url, IMPORT_DIR / name, args.force)


def fetch(url: str, dest: Path, force: bool) -> None:
    """Download ``url`` to ``dest`` unless it is already there."""
    if dest.is_file() and not force:
        print(f"[skip] {dest} already exists ({dest.stat().st_size} bytes). Use --force.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n     -> {dest}")
    request = urllib.request.Request(  # noqa: S310 - trusted https vocabulary URLs
        url, headers={"Accept": "text/turtle, application/rdf+xml;q=0.9"}
    )
    with urllib.request.urlopen(request) as resp:  # noqa: S310 - same
        dest.write_bytes(resp.read())
    print(f"Done: {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()
