"""Gated additive conditioning on frozen CGO embeddings.

Turns the per-channel concept ids the data layer emits into one prior vector per
channel, ready to be added to that channel's value embedding.

The gate is the important part. ``alpha`` is a scalar parameter initialised to
**zero**, so at step 0 the prior contributes nothing and an ontology-aware model is
numerically identical to its naive counterpart. Two things follow: the prior cannot
dominate the data signal before the model has learned how much of it to admit, and
any later divergence between the two variants is attributable to the ontology rather
than to a different initialisation. The same trick stabilises the gated cross-attention
in Flamingo and the zero-initialised connections in ControlNet.

Mechanically this is the bias-only case of FiLM-style feature modulation: the prior
shifts the per-variate features without scaling them.
"""

from contextlib import contextmanager

import torch
from torch import nn

from src.data.components.mapping import ROLES
from src.models.components.cgo2vec_lookup import CGO2VecLookup

# How the per-role vectors are collapsed into one prior per channel. ``sum`` and ``mean``
# push every role through the same projection; ``concat`` lays the roles side by side so
# the projection gets one block of weights per role (W1 e_Prop + W2 e_FoI1 + W3 e_FoI2 +
# W4 e_Actuator), which lets the model weight the roles differently. A missing role is a zero
# block under all three.
ROLE_REDUCTIONS = ("sum", "mean", "concat")

# Fixed seed for the conditioning branch's own parameters. Hydra builds the conditioner
# before the backbone, so without this the branch's init would consume global RNG and the
# naive / ctrl / random / shuffled / cgo backbones would start from *different* weights at
# the same training seed. Forking the RNG here keeps the backbone init paired across arms.
PRIOR_INIT_SEED = 0x5EED


def center_rows(pooled: torch.Tensor, has_concept: torch.Tensor) -> torch.Tensor:
    """Remove the direction every channel shares, then put each row back on the unit sphere.

    Word2vec-style tables are anisotropic: every vector leans the same way, and summing
    roles adds the concepts most channels share (a greenhouse measurement, a number) to
    every row again. That common component dominates the cosine between channels and
    hides the part that tells them apart. Subtracting the mean over the channels that have
    a concept removes only that shared part; channels the ontology puts close stay close.
    Channels without a concept stay exactly zero so ``has_concept`` masking is unchanged.

    :param pooled: ``(N, D)`` pooled per-channel vectors.
    :param has_concept: ``(N, 1)`` bool, True where the channel has any concept.
    :return: ``(N, D)`` centred, unit-norm rows; zero rows where ``has_concept`` is False.
    """
    mask = has_concept.to(pooled.dtype)
    n_live = mask.sum().clamp(min=1.0)
    mean = (pooled * mask).sum(dim=0, keepdim=True) / n_live
    out = (pooled - mean) * mask
    norm = out.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-9, out / norm.clamp(min=1e-9), torch.zeros_like(out))


@contextmanager
def seeded_init(seed: int = PRIOR_INIT_SEED):
    """Build parameters under a fixed seed without disturbing the global RNG stream."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


class OntologyConditioner(nn.Module):
    """Map concept ids to a gated, projected prior per channel."""

    def __init__(
        self,
        lookup: CGO2VecLookup,
        out_dim: int,
        role_reduction: str = "sum",
        gate_init: float = 0.0,
        layer_norm: bool = True,
        shuffle_seed: int | None = None,
        center: bool = False,
        n_roles: int | None = None,
    ) -> None:
        """Build the conditioning branch around a frozen embedding table.

        :param lookup: The frozen CGO2Vec table; supplies ``embedding_dim`` and
            already maps ``-1`` to a zero padding row.
        :param out_dim: Width of the value embedding the prior is added to.
        :param role_reduction: How to collapse the role axis: ``sum``, ``mean`` or
            ``concat`` (roles side by side, so the projection is ``n_roles`` times wider).
        :param gate_init: Initial gate value; 0.0 makes the aware model start
            identical to the naive one.
        :param layer_norm: Normalise the projected prior, so its scale does not
            depend on the embedding method's vector norms.
        :param shuffle_seed: The shuffled control. When set, the pooled per-channel
            vectors are permuted among the channels that have a concept, with a fixed
            seeded permutation: the same set of vectors, the wrong channels. The
            ``has_concept`` mask is untouched, so this arm is masked exactly like the
            CGO one. Pair it with the training seed.
        :param center: Subtract the mean pooled vector over the channels that have a
            concept and renormalise each row (see :func:`center_rows`). Removes the
            component every channel shares so the priors separate the channels better,
            while keeping the ontology's neighbourhoods. Applied before the shuffle.
        :param n_roles: Width of the role axis the ids will have; only ``concat`` needs it
            to size the projection. Defaults to ``len(mapping.ROLES)``.
        """
        super().__init__()
        if role_reduction not in ROLE_REDUCTIONS:
            raise ValueError(
                f"role_reduction must be one of {ROLE_REDUCTIONS}, got {role_reduction!r}"
            )
        if layer_norm and out_dim == 1:
            # LayerNorm subtracts the mean over the feature axis, and with one feature
            # that is the feature itself, so the prior would be identically zero and the
            # ontology-aware model would stay equal to the naive one forever.
            raise ValueError(
                "layer_norm=True with out_dim=1 zeroes the prior identically. "
                "Set layer_norm=false for scalar priors, such as the per-channel gains "
                "used by LinearForecaster."
            )
        self.lookup = lookup
        self.out_dim = out_dim
        self.role_reduction = role_reduction
        self.shuffle_seed = None if shuffle_seed is None else int(shuffle_seed)
        self.center = bool(center)
        self.n_roles = len(ROLES) if n_roles is None else int(n_roles)
        in_dim = lookup.embedding_dim * (self.n_roles if role_reduction == "concat" else 1)
        with seeded_init():
            self.project = nn.Linear(in_dim, out_dim)
            self.norm = nn.LayerNorm(out_dim) if layer_norm else nn.Identity()
        self.alpha = nn.Parameter(torch.full((1,), float(gate_init)))

    def _shuffle(self, pooled: torch.Tensor, has_concept: torch.Tensor) -> torch.Tensor:
        """Permute the pooled vectors among the channels that have a concept."""
        idx = has_concept.squeeze(-1).nonzero().squeeze(-1)
        if idx.numel() < 2:
            return pooled
        gen = torch.Generator().manual_seed(self.shuffle_seed)
        perm = torch.randperm(idx.numel(), generator=gen).to(idx.device)
        out = pooled.clone()
        out[idx] = pooled[idx[perm]]
        return out

    def forward(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """Return the gated prior for each channel.

        :param concept_ids: ``(N, R)`` int64 canonical entity ids, ``-1`` where a
            role has no CGO counterpart.
        :return: ``(N, out_dim)`` prior, zero for channels with no concept at all.
        """
        vectors = self.lookup(concept_ids)  # (N, R, D_v)
        if self.role_reduction == "concat":
            if vectors.shape[-2] != self.n_roles:
                raise ValueError(
                    f"concat conditioner was built for {self.n_roles} roles but got "
                    f"concept_ids with {vectors.shape[-2]}; pass n_roles to match the mapping."
                )
            pooled = vectors.flatten(-2)  # (N, R * D_v)
        elif self.role_reduction == "mean":
            pooled = vectors.mean(dim=-2)
        else:
            pooled = vectors.sum(dim=-2)

        # A channel with no concept in any role must contribute exactly nothing.
        # Its pooled vector is zero, but the projection's bias and LayerNorm's shift
        # would still leak a constant into it, which would act as a spurious learned
        # channel identity — precisely what the naive baseline is supposed to lack.
        has_concept = (concept_ids >= 0).any(dim=-1, keepdim=True)
        if self.center:
            pooled = center_rows(pooled, has_concept)
        if self.shuffle_seed is not None:
            pooled = self._shuffle(pooled, has_concept)
        prior = self.alpha * self.norm(self.project(pooled))
        return prior * has_concept

    def extra_repr(self) -> str:
        """Summarise the branch for ``print(model)``."""
        s = f"out_dim={self.out_dim}, role_reduction={self.role_reduction}"
        if self.shuffle_seed is not None:
            s += f", shuffle_seed={self.shuffle_seed}"
        if self.center:
            s += ", center=True"
        return s
