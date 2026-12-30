"""Resolve GreenLight channels to CGO concept ids.

The mapping YAML (``configs/mapping/variable_cgo_mapping_v*.yaml``) records, per
variable, which CGO concept fills each *role*. This module turns those roles into the
integer ids ``CGO2VecLookup`` expects.

Roles, in the column order of ``concept_ids`` (mapping v1.x names):

============  ==============================================  =============================
role          meaning                                         key in v0.1 - v0.3 files
============  ==============================================  =============================
``Prop``      the Observed Property, the main entity          ``observed_property``
``FoI1``      the first Feature of Interest                   ``feature_of_interest``
``FoI2``      a second Feature of Interest                    ``qualifier`` (v0.3 only)
``Actuator``  the device that controls the channel's quantity  none (v1.1 and later)
============  ==============================================  =============================

``FoI2`` names one more CGO concept that narrows the observation: ``Sunlight`` for the
instantaneous global radiation, ``Canopy`` for the interlighting, ``Ground`` for the
outdoor soil temperature. It exists to break ties: channel pairs whose other roles
coincide would otherwise receive identical priors. v1.0 has the content of v0.3 under the
new key names; the old keys are still read, so v0.1 - v0.3 files load unchanged.

``Actuator`` (v1.1) names the device in the channel's control loop, after
``sosa:Actuator``: the heating pipe for the air temperature, the ventilation window for
the vapour pressure, and so on. It is the same class as the FoI1 of the control channel
that records the device's state, so each control loop becomes a concept the two channels
share. Files without the key, v0.1 to v1.0, load with the role empty.

The result is ``concept_ids`` of shape ``(N, len(ROLES))``: one row per channel, one
column per role. ``-1`` marks a role with no CGO counterpart, which the lookup maps to its
zero padding row, so unmapped channels simply contribute nothing to the prior.

Ids are Stage A's canonical ``entity_id`` from ``entities.parquet``, which is also the
row axis of the Stage B embedding matrices, so a channel indexes the same concept
regardless of embedding method.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

# Column order of the role axis; also the order the model reduces over. Under ``sum`` the
# order is irrelevant; under ``concat`` each position gets its own projection block.
ROLES: tuple[str, ...] = ("Prop", "FoI1", "FoI2", "Actuator")

# YAML keys that fill each role, first match wins. v1.0 files use the role name itself;
# v0.1 - v0.3 used the observation-pattern names and stay readable through the aliases.
ROLE_KEYS: dict[str, tuple[str, ...]] = {
    "Prop": ("Prop", "observed_property"),
    "FoI1": ("FoI1", "feature_of_interest"),
    "FoI2": ("FoI2", "qualifier"),
    "Actuator": ("Actuator",),
}

# The observation legs proper; FoI2 and Actuator are optional and do not count for coverage.
OBSERVATION_ROLES: tuple[str, ...] = ROLES[:2]

# Id used for "this channel has no concept in this role".
NO_CONCEPT = -1


def role_iri(entry: dict[str, Any], role: str) -> str | None:
    """The (unexpanded) IRI a mapping entry gives for ``role``, or ``None`` if absent."""
    for key in ROLE_KEYS[role]:
        if key in entry:
            return entry[key]
    return None


@dataclass
class MappingCoverage:
    """How well a channel set is covered by the mapping."""

    n_channels: int
    both_roles: int
    one_role: int
    no_roles: int
    by_status: dict[str, int] = field(default_factory=dict)
    unmapped_channels: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"{self.both_roles}/{self.n_channels} channels resolve both roles, "
            f"{self.one_role} one role, {self.no_roles} none; status={self.by_status}"
        )


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load and lightly validate the mapping YAML.

    :param path: Path to the mapping file.
    :return: The parsed mapping document.
    :raises FileNotFoundError: If the file is absent.
    :raises ValueError: If the document lacks a ``variables`` section.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Variable mapping not found: {p}\n"
            "See configs/mapping/variable_cgo_mapping_v1.0.yaml for the expected shape."
        )
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if "variables" not in doc:
        raise ValueError(f"{p}: mapping document has no 'variables' section")
    return doc


def _expand(iri: str | None, namespace: str) -> str | None:
    """Expand a ``cgo:Local`` shorthand into a full IRI."""
    if iri is None:
        return None
    return f"{namespace}{iri.split(':', 1)[1]}" if iri.startswith("cgo:") else iri


def resolve_concept_ids(
    channels: Sequence[str],
    mapping_path: str | Path,
    registry_path: str | Path,
) -> tuple[np.ndarray, MappingCoverage]:
    """Resolve each channel's roles to canonical ``entity_id``s.

    :param channels: Ordered channel names; defines the row order of the result.
    :param mapping_path: The variable mapping YAML.
    :param registry_path: Stage A's ``entities.parquet``.
    :return: ``(concept_ids (N, len(ROLES)) int64, coverage)``.
    :raises FileNotFoundError: If the mapping or registry is absent.
    :raises ValueError: If the mapping references IRIs that are not in the registry,
        or omits a channel entirely.
    """
    doc = load_mapping(mapping_path)
    namespace: str = doc.get("namespace", "")
    variables: dict[str, dict] = doc["variables"]

    registry = Path(registry_path)
    if not registry.is_file():
        raise FileNotFoundError(
            f"Ontology registry not found: {registry}\n"
            "Run Stage A first:  uv run python src/build_ontology.py"
        )
    table = pd.read_parquet(registry, columns=["entity_id", "iri"])
    id_of: dict[str, int] = dict(zip(table["iri"], table["entity_id"], strict=False))

    missing_channels = [c for c in channels if c not in variables]
    if missing_channels:
        raise ValueError(
            f"Mapping {Path(mapping_path).name} does not cover channel(s) {missing_channels}. "
            "Every channel needs an entry, even if all roles are null (status: gap)."
        )

    ids = np.full((len(channels), len(ROLES)), NO_CONCEPT, dtype=np.int64)
    unknown_iris: dict[str, str] = {}
    by_status: dict[str, int] = {}
    unmapped: list[str] = []

    for row, channel in enumerate(channels):
        entry = variables[channel] or {}
        status = str(entry.get("status", "unspecified"))
        by_status[status] = by_status.get(status, 0) + 1

        for col, role in enumerate(ROLES):
            iri = _expand(role_iri(entry, role), namespace)
            if iri is None:
                continue
            if iri not in id_of:
                # Collect rather than fail fast, so one run reports every bad IRI.
                unknown_iris[f"{channel}.{role}"] = iri
                continue
            ids[row, col] = int(id_of[iri])

        if not (ids[row] != NO_CONCEPT).any():
            unmapped.append(channel)

    if unknown_iris:
        listing = "\n".join(f"  {k}: {v}" for k, v in sorted(unknown_iris.items()))
        raise ValueError(
            f"{len(unknown_iris)} IRI(s) in {Path(mapping_path).name} are not in the "
            f"ontology registry {registry.name}:\n{listing}\n"
            "Fix the mapping (or extend CGO). Use null for a role with no counterpart."
        )

    # Coverage is about the observation legs; FoI2 is a bonus, not a gap.
    resolved = (ids[:, : len(OBSERVATION_ROLES)] != NO_CONCEPT).sum(axis=1)
    coverage = MappingCoverage(
        n_channels=len(channels),
        both_roles=int((resolved == len(OBSERVATION_ROLES)).sum()),
        one_role=int((resolved == 1).sum()),
        no_roles=int((resolved == 0).sum()),
        by_status=by_status,
        unmapped_channels=unmapped,
    )
    log.info(f"Concept id coverage: {coverage.summary()}")
    if unmapped:
        log.info(f"  channels with no concept (zero prior): {unmapped}")
    return ids, coverage
