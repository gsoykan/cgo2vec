"""Tests for the frozen CGO2Vec ontology-embedding lookup.

Unit tests use tiny in-memory synthetic matrices (no fixture file, no disk). The
real Stage B artifacts are gitignored, so tests that read them are skip-guarded.
"""

import numpy as np
import pytest
import rootutils
import torch

from src.models.components.cgo2vec_lookup import (
    CGO2VecLookup,
    assemble_aligned_matrix,
    load_method_matrix,
    randomize_covered_rows,
)

ROOT = rootutils.find_root(indicator=".project-root")
REAL_VECTORS = ROOT / "data" / "artifacts" / "embeddings" / "rdf2vec" / "cgo-v2.4" / "vectors.npy"


def _method(vectors: list[list[float]], entity_ids: list[int]) -> dict:
    v = np.asarray(vectors, dtype=np.float32)
    return {"vectors": v, "entity_ids": list(entity_ids), "dim": int(v.shape[1])}


def _simple(**kwargs) -> tuple[np.ndarray, dict]:
    """3 entities (ids 0,1,2); method 'a' covers 0 and 2, so id 1 is OOV."""
    per = {"a": _method([[1.0, 0.0], [0.0, 2.0]], [0, 2])}
    return assemble_aligned_matrix(per, ["a"], num_entities=3, **kwargs)


def _lookup(**kwargs) -> CGO2VecLookup:
    weight, info = _simple(**kwargs)
    return CGO2VecLookup(torch.from_numpy(weight), padding_idx=info["padding_idx"])


@pytest.mark.parametrize("batch_size", [1, 4])
def test_forward_shape(batch_size: int) -> None:
    """Concept ids [B, N] map to vectors [B, N, D_v]."""
    lookup = _lookup()
    out = lookup(torch.zeros((batch_size, 5), dtype=torch.long))
    assert out.shape == (batch_size, 5, 2)


def test_single_dim_and_padding_index() -> None:
    """single mode keeps D_v = method dim; padding row is appended at num_entities."""
    _, info = _simple()
    assert info["embedding_dim"] == 2
    assert info["num_entities"] == 3
    assert info["num_embeddings"] == 4
    assert info["padding_idx"] == 3
    assert info["coverage"] == {"a": 2}


def test_alignment_correctness() -> None:
    """A covered entity_id returns exactly its L2-normalized source vector."""
    lookup = _lookup(normalize=True)
    out = lookup(torch.tensor([0, 2]))
    assert torch.allclose(out, torch.tensor([[1.0, 0.0], [0.0, 1.0]]), atol=1e-5)


def test_oov_fill_zero() -> None:
    """A registry id absent from the method's vocab is zero under oov_fill=zero."""
    lookup = _lookup(oov_fill="zero")
    assert torch.allclose(lookup(torch.tensor(1)), torch.zeros(2))


def test_oov_fill_mean() -> None:
    """Under oov_fill=mean, the OOV row is the method mean; padding stays zero."""
    per = {"a": _method([[1.0, 0.0], [0.0, 2.0]], [0, 2])}
    weight, info = assemble_aligned_matrix(
        per, ["a"], num_entities=3, oov_fill="mean", normalize=False
    )
    lookup = CGO2VecLookup(torch.from_numpy(weight), padding_idx=info["padding_idx"])
    assert torch.allclose(lookup(torch.tensor(1)), torch.tensor([0.5, 1.0]), atol=1e-6)
    assert torch.allclose(lookup(torch.tensor(3)), torch.zeros(2))


def test_padding_and_negative_remap() -> None:
    """The padding row is zero; negative ids are remapped to it."""
    lookup = _lookup()
    assert torch.allclose(lookup(torch.tensor(3)), torch.zeros(2))
    assert torch.allclose(lookup(torch.tensor(-1)), torch.zeros(2))


def test_frozen_grad() -> None:
    """trainable=False: the table requires no grad and receives none on backward."""
    weight, info = _simple()
    lookup = CGO2VecLookup(
        torch.from_numpy(weight), padding_idx=info["padding_idx"], trainable=False
    )
    assert lookup.embedding.weight.requires_grad is False
    head = torch.nn.Linear(2, 1)
    head(lookup(torch.tensor([[0, 2]]))).sum().backward()
    assert lookup.embedding.weight.grad is None


def test_trainable_grad() -> None:
    """trainable=True: gradient flows into the table."""
    weight, info = _simple()
    lookup = CGO2VecLookup(
        torch.from_numpy(weight), padding_idx=info["padding_idx"], trainable=True
    )
    assert lookup.embedding.weight.requires_grad is True
    lookup(torch.tensor([[0, 2]])).float().sum().backward()
    assert lookup.embedding.weight.grad is not None


def test_normalize_unit_norm() -> None:
    """Covered rows are unit-norm when normalize=True."""
    lookup = _lookup(normalize=True)
    for i in (0, 2):
        assert lookup(torch.tensor(i)).norm().item() == pytest.approx(1.0, abs=1e-5)


def test_concat_dim() -> None:
    """concat stacks per-method blocks: D_v = sum of dims, aligned by entity_id."""
    per = {
        "a": _method([[1.0, 0.0], [0.0, 2.0]], [0, 2]),
        "b": _method([[1.0, 1.0, 1.0]], [1]),
    }
    weight, info = assemble_aligned_matrix(per, ["a", "b"], num_entities=3, mode="concat")
    assert info["embedding_dim"] == 5
    assert weight.shape == (4, 5)
    assert info["coverage"] == {"a": 2, "b": 1}


def test_sum_and_average() -> None:
    """sum adds overlapping methods; average divides by the covering-method count."""
    per = {"a": _method([[2.0, 0.0]], [0]), "b": _method([[0.0, 4.0]], [0])}
    w_sum, info = assemble_aligned_matrix(
        per, ["a", "b"], num_entities=1, mode="sum", normalize=False
    )
    assert info["embedding_dim"] == 2
    assert np.allclose(w_sum[0], [2.0, 4.0])
    w_avg, _ = assemble_aligned_matrix(
        per, ["a", "b"], num_entities=1, mode="average", normalize=False
    )
    assert np.allclose(w_avg[0], [1.0, 2.0])


def test_single_mode_rejects_multiple_methods() -> None:
    per = {"a": _method([[1.0]], [0]), "b": _method([[2.0]], [0])}
    with pytest.raises(ValueError, match="single"):
        assemble_aligned_matrix(per, ["a", "b"], num_entities=1, mode="single")


def test_duplicate_entity_id_raises() -> None:
    per = {"a": _method([[1.0], [2.0]], [0, 0])}
    with pytest.raises(ValueError, match="duplicate"):
        assemble_aligned_matrix(per, ["a"], num_entities=1, mode="single")


def test_entity_id_out_of_range_raises() -> None:
    per = {"a": _method([[1.0]], [5])}
    with pytest.raises(ValueError, match="num_entities"):
        assemble_aligned_matrix(per, ["a"], num_entities=3, mode="single")


def test_forward_out_of_range_raises() -> None:
    lookup = _lookup()
    with pytest.raises(IndexError, match="out of range"):
        lookup(torch.tensor([999]))


def test_load_method_matrix_missing() -> None:
    """Missing artifacts return None rather than raising."""
    assert load_method_matrix("nonexistent-dir", "rdf2vec", "cgo-v2.4") is None


@pytest.mark.skipif(not REAL_VECTORS.is_file(), reason="Stage B artifacts not present")
def test_load_method_matrix_real() -> None:
    """The loader reads the real rdf2vec artifacts, row-aligned to entity_ids."""
    loaded = load_method_matrix(
        str(ROOT / "data" / "artifacts" / "embeddings"), "rdf2vec", "cgo-v2.4"
    )
    assert loaded is not None
    assert loaded["dim"] == 100
    assert loaded["vectors"].shape[0] == len(loaded["entity_ids"])


@pytest.mark.skipif(not REAL_VECTORS.is_file(), reason="Stage B artifacts not present")
def test_from_artifacts_real() -> None:
    """End-to-end load of the real rdf2vec artifacts: 663 entities + padding row."""
    embeddings_dir = str(ROOT / "data" / "artifacts" / "embeddings")
    ontology_dir = str(ROOT / "data" / "artifacts" / "ontology" / "cgo-v2.4")
    lookup = CGO2VecLookup.from_artifacts(
        embeddings_dir, "cgo-v2.4", ontology_dir=ontology_dir, methods=["rdf2vec"]
    )
    assert lookup.embedding_dim == 100
    assert lookup.num_entities == 663
    assert lookup.num_embeddings == 664
    out = lookup(torch.tensor([[0, 1, lookup.padding_idx]]))
    assert out.shape == (1, 3, 100)
    assert torch.allclose(out[0, 2], torch.zeros(100))  # padding row is zero


@pytest.mark.skipif(not REAL_VECTORS.is_file(), reason="Stage B artifacts not present")
def test_config_instantiates() -> None:
    """The Hydra leaf config parses and instantiates via its _target_ classmethod."""
    import hydra
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(ROOT / "configs" / "model" / "components" / "cgo2vec_lookup.yaml")
    # Replace the ${paths.data_dir} interpolations (undefined outside a full run).
    cfg.embeddings_dir = str(ROOT / "data" / "artifacts" / "embeddings")
    cfg.ontology_dir = str(ROOT / "data" / "artifacts" / "ontology" / "cgo-v2.4")
    lookup = hydra.utils.instantiate(cfg)
    assert isinstance(lookup, CGO2VecLookup)
    assert lookup.embedding_dim == 100


# ── random-frozen control ─────────────────────────────────────────────────────
def test_random_seed_replaces_only_covered_rows() -> None:
    """Covered rows become unit-norm Gaussians; OOV and padding rows stay zero."""
    weight, info = _simple(normalize=True)
    out = randomize_covered_rows(weight, info["padding_idx"], seed=7)
    assert out.shape == weight.shape
    assert out.dtype == weight.dtype
    assert np.allclose(out[1], 0.0), "OOV row must stay zero"
    assert np.allclose(out[info["padding_idx"]], 0.0), "padding row must stay zero"
    for row in (0, 2):
        assert np.linalg.norm(out[row]) == pytest.approx(1.0, abs=1e-5)
        assert not np.allclose(out[row], weight[row])


def test_random_seed_is_deterministic_and_seed_sensitive() -> None:
    """The same seed gives the same table; another seed gives another."""
    weight, info = _simple()
    a = randomize_covered_rows(weight, info["padding_idx"], seed=1)
    b = randomize_covered_rows(weight, info["padding_idx"], seed=1)
    c = randomize_covered_rows(weight, info["padding_idx"], seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_random_seed_keeps_entity_tying() -> None:
    """Two channels that share a concept still share a row: tying survives, geometry does not."""
    weight, info = _simple()
    lookup = CGO2VecLookup(
        torch.from_numpy(randomize_covered_rows(weight, info["padding_idx"], seed=3)),
        padding_idx=info["padding_idx"],
    )
    out = lookup(torch.tensor([[0, 0], [2, -1]]))
    torch.testing.assert_close(out[0, 0], out[0, 1])
    assert torch.allclose(out[1, 1], torch.zeros(2))


@pytest.mark.skipif(not REAL_VECTORS.is_file(), reason="Stage B artifacts not present")
def test_from_artifacts_random_seed_rejects_trainable() -> None:
    """A trainable random table is the learned-prior control, not this one."""
    embeddings_dir = str(ROOT / "data" / "artifacts" / "embeddings")
    with pytest.raises(ValueError, match="trainable"):
        CGO2VecLookup.from_artifacts(
            embeddings_dir, "cgo-v2.4", num_entities=663, random_seed=1, trainable=True
        )


@pytest.mark.skipif(not REAL_VECTORS.is_file(), reason="Stage B artifacts not present")
def test_from_artifacts_random_seed_real() -> None:
    """On the real table the random control keeps the shape and the zero padding row."""
    embeddings_dir = str(ROOT / "data" / "artifacts" / "embeddings")
    real = CGO2VecLookup.from_artifacts(embeddings_dir, "cgo-v2.4", num_entities=663)
    rnd = CGO2VecLookup.from_artifacts(embeddings_dir, "cgo-v2.4", num_entities=663, random_seed=5)
    assert rnd.num_embeddings == real.num_embeddings
    assert rnd.embedding_dim == real.embedding_dim
    assert not torch.allclose(rnd.embedding.weight[0], real.embedding.weight[0])
    assert torch.allclose(rnd.embedding.weight[rnd.padding_idx], torch.zeros(100))
