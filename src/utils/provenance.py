"""Provenance record helper shared by every pipeline stage.

Each stage writes a ``provenance.json`` next to its artifacts so a run is
reproducible and auditable: it records the source file hash, the resolved
config, the seed, the git commit, tool versions and a timestamp.
"""

import hashlib
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def _file_sha256(path: Path) -> str | None:
    """Return the SHA-256 of a file, or ``None`` if it does not exist."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    """Return the current git commit SHA, or ``None`` if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git resolved from PATH is intended
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _pkg_versions(packages: list[str]) -> dict[str, str | None]:
    """Map each package name to its installed version (``None`` if absent)."""
    out: dict[str, str | None] = {}
    for pkg in packages:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def build_provenance(
    source_path: str | Path,
    cfg: DictConfig,
    seed: int,
    *,
    tool_packages: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a provenance record for a pipeline stage.

    :param source_path: The stage's primary input file (hashed for provenance).
    :param cfg: The Hydra config (subtree) driving the stage; snapshotted.
    :param seed: The random seed used by the stage.
    :param tool_packages: Package names whose installed versions to record.
    :param extra: Extra key/values to merge into the record (e.g. counts).
    :return: A JSON-serializable provenance dict.
    """
    src = Path(source_path)
    try:
        config_snapshot = OmegaConf.to_container(cfg, resolve=True)
    except Exception as ex:  # snapshot must never break a run
        log.warning(f"Could not fully resolve config for provenance: {ex}")
        config_snapshot = OmegaConf.to_container(cfg, resolve=False)

    record: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "source": {
            "path": str(src),
            "name": src.name,
            "sha256": _file_sha256(src),
            "bytes": src.stat().st_size if src.is_file() else None,
        },
        "seed": seed,
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "tool_versions": _pkg_versions(tool_packages or []),
        "config": config_snapshot,
    }
    if extra:
        record.update(extra)
    return record
