"""Frozen CGO2Vec ontology-embedding lookup.

Maps CGO concept ids ``[..., N]`` to their pretrained RDF2Vec / OWL2Vec vectors
``[..., N, D_v]`` via a frozen ``nn.Embedding`` — the green "CGO2Vec Lookup" box
in the fusion architecture. The heavy work (walks + word2vec) already happened in
Stage B; this module only reads the on-disk artifacts and serves rows.

Reads the Stage B artifact contract (see ``src/embeddings/__init__``):

- ``vectors.npy``     float32 ``(n_rows, dim)`` — one row per embedded entity
- ``entity_ids.json`` canonical ``entity_id`` per row (``-1`` if not in the
                      Stage A registry) — the alignment key used here

The table is indexed by canonical ``entity_id`` (Stage A registry, 0..N-1), so
RDF2Vec and OWL2Vec share one id axis. A reserved padding row (index
``num_entities``) holds a zero vector for "this variate has no concept"; concepts
absent from a method's vocab are filled per ``oov_fill``.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

_VALID_MODES = ("single", "concat", "sum", "average")
_VALID_FILLS = ("zero", "mean")


def load_method_matrix(embeddings_dir: str, method: str, version: str) -> dict[str, Any] | None:
    """Load one method's raw vectors + canonical entity ids.

    :param embeddings_dir: ``data/artifacts/embeddings`` root.
    :param method: Method subdir, e.g. ``rdf2vec`` or ``owl2vec``.
    :param version: Dataset version tag, e.g. ``cgo-v2.4``.
    :return: ``{vectors, entity_ids, dim}`` or ``None`` if artifacts are missing
        (mirrors ``compare.load_method``'s None-on-missing contract).
    """
    base = Path(embeddings_dir) / method / version
    vec_path, ids_path = base / "vectors.npy", base / "entity_ids.json"
    if not (vec_path.is_file() and ids_path.is_file()):
        return None
    vectors = np.load(vec_path)
    entity_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if vectors.ndim != 2:
        raise ValueError(f"[{method}] vectors.npy must be 2D, got {vectors.shape}")
    if vectors.shape[0] != len(entity_ids):
        raise ValueError(
            f"[{method}] vectors/entity_ids mismatch: {vectors.shape[0]} vs {len(entity_ids)}"
        )
    return {
        "vectors": vectors,
        "entity_ids": [int(i) for i in entity_ids],
        "dim": int(vectors.shape[1]),
    }


def randomize_covered_rows(weight: np.ndarray, padding_idx: int | None, seed: int) -> np.ndarray:
    """Replace every covered row of an aligned matrix with a seeded unit-norm Gaussian.

    The random-frozen control: the same table shape, coverage and entity tying as the
    real one (two channels that share a CGO concept still share a row), but no
    ontology geometry. A row counts as covered when any entry is non-zero, so OOV rows
    under ``oov_fill='zero'`` and the padding row stay exactly zero and the conditioner's
    ``has_concept`` masking is unchanged.

    :param weight: ``(num_emb, D)`` aligned matrix from :func:`assemble_aligned_matrix`.
    :param padding_idx: Index of the padding row, kept at zero.
    :param seed: Generator seed; the same seed gives the same table.
    :return: A new array of the same shape and dtype.
    """
    out = np.array(weight, copy=True)
    covered = np.any(out != 0, axis=1)
    if padding_idx is not None:
        covered[padding_idx] = False
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((int(covered.sum()), out.shape[1]))
    draws /= np.linalg.norm(draws, axis=1, keepdims=True) + 1e-9
    out[covered] = draws.astype(out.dtype)
    return out


def _aligned_block(
    method: str,
    data: dict[str, Any],
    num_emb: int,
    num_entities: int,
    padding_idx: int | None,
    *,
    normalize: bool,
    oov_fill: str,
) -> tuple[np.ndarray, int]:
    """Scatter one method's rows into an ``entity_id``-indexed block.

    :return: ``(block (num_emb, dim), n_covered)``. OOV rows are zero (or the
        method mean when ``oov_fill='mean'``); the padding row is always zero.
    """
    V = np.asarray(data["vectors"], dtype=np.float64)
    ids, dim = data["entity_ids"], data["dim"]
    if V.shape[0] != len(ids):
        raise ValueError(f"[{method}] vectors/entity_ids mismatch: {V.shape[0]} vs {len(ids)}")
    if normalize:
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)  # compare.py:41
    block = np.zeros((num_emb, dim), dtype=np.float64)
    if oov_fill == "mean" and V.shape[0]:
        block[:] = V.mean(axis=0, keepdims=True)
    seen: set[int] = set()
    for row, eid in enumerate(ids):
        if eid < 0:
            continue  # not in registry — defensive; absent on disk today
        if eid >= num_entities:
            raise ValueError(f"[{method}] entity_id {eid} >= num_entities {num_entities}")
        if eid in seen:
            raise ValueError(f"[{method}] duplicate entity_id {eid}")
        seen.add(eid)
        block[eid] = V[row]
    if padding_idx is not None:
        block[padding_idx] = 0.0
    return block, len(seen)


def assemble_aligned_matrix(
    per_method: dict[str, dict[str, Any]],
    method_order: list[str],
    num_entities: int,
    *,
    mode: str = "single",
    oov_fill: str = "zero",
    normalize: bool = True,
    add_padding_row: bool = True,
    dtype: str = "float32",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the frozen embedding weight, aligned on canonical ``entity_id``.

    :param per_method: ``{method: {vectors, entity_ids, dim}}`` from
        :func:`load_method_matrix`.
    :param method_order: Methods to include, in order (concat column layout).
    :param num_entities: Registry size; row index == ``entity_id`` for ``0..N-1``.
    :param mode: ``single`` | ``concat`` | ``sum`` | ``average``.
    :param oov_fill: ``zero`` | ``mean`` (applies to ``single``/``concat`` only).
    :param normalize: L2-normalize each row before assembly.
    :param add_padding_row: Append a zero row at index ``num_entities`` for "no concept".
    :return: ``(weight (num_emb, D_v), info)``.
    """
    if not method_order:
        raise ValueError("method_order must be non-empty")
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown mode '{mode}', expected one of {_VALID_MODES}")
    if oov_fill not in _VALID_FILLS:
        raise ValueError(f"unknown oov_fill '{oov_fill}', expected one of {_VALID_FILLS}")
    if mode == "single" and len(method_order) != 1:
        raise ValueError(f"mode='single' needs exactly one method, got {method_order}")

    dims = [per_method[m]["dim"] for m in method_order]
    if mode in ("sum", "average") and len(set(dims)) != 1:
        raise ValueError(f"mode='{mode}' needs equal dims across methods, got {dims}")

    num_emb = num_entities + (1 if add_padding_row else 0)
    padding_idx = num_entities if add_padding_row else None
    coverage: dict[str, int] = {}

    if mode in ("single", "concat"):
        blocks = []
        for m in method_order:
            block, n = _aligned_block(
                m,
                per_method[m],
                num_emb,
                num_entities,
                padding_idx,
                normalize=normalize,
                oov_fill=oov_fill,
            )
            blocks.append(block)
            coverage[m] = n
        weight = np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]
    else:  # sum / average
        dim = dims[0]
        weight = np.zeros((num_emb, dim), dtype=np.float64)
        count = np.zeros((num_emb, 1), dtype=np.float64)
        for m in method_order:
            block, n = _aligned_block(
                m,
                per_method[m],
                num_emb,
                num_entities,
                padding_idx,
                normalize=normalize,
                oov_fill="zero",
            )
            covered = np.zeros((num_emb, 1), dtype=np.float64)
            for eid in range(num_entities):
                covered[eid] = 1.0 if np.any(block[eid]) else 0.0
            weight += block
            count += covered
            coverage[m] = n
        if mode == "average":
            weight = weight / np.maximum(count, 1.0)
        if padding_idx is not None:
            weight[padding_idx] = 0.0

    weight = weight.astype(np.dtype(dtype))
    info = {
        "embedding_dim": int(weight.shape[1]),
        "num_entities": int(num_entities),
        "num_embeddings": int(num_emb),
        "padding_idx": padding_idx,
        "method_order": list(method_order),
        "mode": mode,
        "coverage": coverage,
    }
    return weight, info


def _resolve_num_entities(
    ontology_dir: str | None, per_method: dict[str, dict[str, Any]], method_order: list[str]
) -> int:
    """Registry size (authoritative) or, failing that, ``max(entity_id) + 1``."""
    if ontology_dir:
        parquet = Path(ontology_dir) / "entities.parquet"
        if parquet.is_file():
            import pandas as pd

            return len(pd.read_parquet(parquet, columns=["entity_id"]))
        log.warning(f"[cgo2vec-lookup] registry not found at {parquet}; using max(entity_id)+1")
    max_id = max((eid for m in method_order for eid in per_method[m]["entity_ids"]), default=-1)
    return max_id + 1


class CGO2VecLookup(nn.Module):
    """Frozen ``nn.Embedding`` over CGO concept ids → pretrained ontology vectors."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        padding_idx: int | None = None,
        trainable: bool = False,
        remap_negative_to_pad: bool = True,
        method_order: list[str] | None = None,
    ) -> None:
        """Wrap an assembled weight matrix as a (by default frozen) embedding.

        :param weight: ``(num_embeddings, D_v)`` float matrix from
            :func:`assemble_aligned_matrix`.
        :param padding_idx: Zero-vector row for "no concept" (kept zero, grad-free).
        :param trainable: If ``False`` (default), the table is frozen (the snowflake).
        :param remap_negative_to_pad: Map negative ids to ``padding_idx`` in forward.
        """
        super().__init__()
        if not torch.is_tensor(weight):
            weight = torch.as_tensor(weight)
        weight = weight.float()
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D (num_embeddings, dim), got {tuple(weight.shape)}")
        self.embedding = nn.Embedding.from_pretrained(
            weight, freeze=not trainable, padding_idx=padding_idx
        )
        self.num_embeddings, self.embedding_dim = int(weight.shape[0]), int(weight.shape[1])
        self.padding_idx = padding_idx
        self.num_entities = padding_idx if padding_idx is not None else self.num_embeddings
        self.remap_negative_to_pad = remap_negative_to_pad
        self.method_order = list(method_order) if method_order else None
        self.trainable = trainable

    @classmethod
    def from_artifacts(
        cls,
        embeddings_dir: str,
        version: str,
        *,
        ontology_dir: str | None = None,
        num_entities: int | None = None,
        methods: list[str] | tuple[str, ...] = ("rdf2vec",),
        mode: str = "single",
        oov_fill: str = "zero",
        normalize: bool = True,
        trainable: bool = False,
        add_padding_row: bool = True,
        remap_negative_to_pad: bool = True,
        dtype: str = "float32",
        strict: bool = True,
        random_seed: int | None = None,
    ) -> "CGO2VecLookup":
        """Build a lookup from on-disk Stage B artifacts.

        :param embeddings_dir: ``data/artifacts/embeddings`` root.
        :param version: Dataset version tag (e.g. ``cgo-v2.4``).
        :param ontology_dir: Stage A dir with ``entities.parquet`` (for ``num_entities``).
        :param methods: One method (``single``) or several (``concat``/``sum``/``average``).
        :param strict: Raise if a requested method's artifacts are missing (else skip).
        :param random_seed: The random-frozen control. When set, every covered row of
            the assembled table is replaced by a seeded unit-norm Gaussian vector (see
            :func:`randomize_covered_rows`), so the arm has the real table's shape,
            coverage and entity tying but none of the ontology's geometry. Pair it with
            the training seed. Refused together with ``trainable=True``: a trainable
            random table is the learned-prior control, not this one.
        """
        if random_seed is not None and trainable:
            raise ValueError(
                "random_seed with trainable=True is a learned channel prior in disguise; "
                "use LearnedChannelPrior (the ctrl arm) or set trainable=false."
            )
        methods = list(methods)
        per_method: dict[str, dict[str, Any]] = {}
        missing = []
        for m in methods:
            loaded = load_method_matrix(embeddings_dir, m, version)
            if loaded is None:
                missing.append(m)
            else:
                per_method[m] = loaded
        if missing:
            msg = (
                f"No embedding artifacts for {missing} under {embeddings_dir} "
                f"(version={version}). Run Stage B (src/build_embeddings.py) first."
            )
            if strict:
                raise FileNotFoundError(msg)
            log.warning(f"[cgo2vec-lookup] {msg}")

        method_order = [m for m in methods if m in per_method]
        if not method_order:
            raise FileNotFoundError(
                f"No embedding artifacts found under {embeddings_dir} for {methods}."
            )
        if num_entities is None:
            num_entities = _resolve_num_entities(ontology_dir, per_method, method_order)

        weight, info = assemble_aligned_matrix(
            per_method,
            method_order,
            num_entities,
            mode=mode,
            oov_fill=oov_fill,
            normalize=normalize,
            add_padding_row=add_padding_row,
            dtype=dtype,
        )
        if random_seed is not None:
            weight = randomize_covered_rows(weight, info["padding_idx"], int(random_seed))
            info["random_seed"] = int(random_seed)
        log.info(
            f"[cgo2vec-lookup] mode={mode} D_v={info['embedding_dim']} "
            f"num_entities={num_entities} coverage={info['coverage']}"
            + (f" RANDOM-FROZEN seed={random_seed}" if random_seed is not None else "")
        )
        return cls(
            torch.from_numpy(weight),
            padding_idx=info["padding_idx"],
            trainable=trainable,
            remap_negative_to_pad=remap_negative_to_pad,
            method_order=info["method_order"],
        )

    def forward(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """Look up concept ids ``[..., N]`` → vectors ``[..., N, D_v]``.

        :param concept_ids: Long tensor of canonical ``entity_id``s (any leading dims).
        :return: The gathered pretrained vectors.
        """
        ids = concept_ids if torch.is_tensor(concept_ids) else torch.as_tensor(concept_ids)
        ids = ids.long()
        if self.remap_negative_to_pad and self.padding_idx is not None:
            ids = ids.masked_fill(ids < 0, self.padding_idx)
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.num_embeddings):
            raise IndexError(
                f"concept id out of range [0, {self.num_embeddings}); "
                f"got min={int(ids.min())}, max={int(ids.max())}"
            )
        return self.embedding(ids)


if __name__ == "__main__":
    # Smoke: 3 entities (ids 0,1,2), method covers 0 and 2; id 1 is OOV, id 3 is padding.
    rng = np.random.default_rng(0)
    _demo = {"demo": {"vectors": rng.standard_normal((2, 4)), "entity_ids": [0, 2], "dim": 4}}
    _w, _info = assemble_aligned_matrix(_demo, ["demo"], num_entities=3, mode="single")
    _lk = CGO2VecLookup(torch.from_numpy(_w), padding_idx=_info["padding_idx"])
    print(_info)
    print(_lk(torch.tensor([[0, 1, 2, 3]])).shape)  # [1, 4, 4]; ids 1 (OOV) & 3 (pad) -> zeros
