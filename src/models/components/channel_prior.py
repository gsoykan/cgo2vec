"""Learned per-channel prior: the control that separates "the ontology" from "identity".

``OntologyConditioner`` gives each channel a vector derived from frozen CGO embeddings.
Any gain it produces has two possible sources: the *content* of those vectors, or the
mere fact that channels now carry an identity at all. This module supplies the second on
its own. It is a free ``nn.Embedding`` over channels, passed through the same LayerNorm
and zero-init gate, so it is drop-in for the conditioner in every backbone:

=====================  ===========================================================
variant                what it isolates
=====================  ===========================================================
naive                  no channel identity
``LearnedChannelPrior``  identity, learned from data with no structure imposed
``OntologyConditioner``  identity with the ontology's grouping and geometry
=====================  ===========================================================

If CGO beats the learned prior, the ontology's structure helps beyond identity. If they
tie, the ontology only supplied identity. If the learned prior wins, the ontology's tying
(several channels share one CGO vector) is a constraint that hurts.

To keep the comparison fair the learned prior is **masked exactly like the CGO one**:
a channel that has no concept in any role receives a zero prior here too. Otherwise the
control would give identity to two channels the ontology cannot, and the comparison
would no longer be about content.
"""

import torch
from torch import nn

from src.models.components.ontology_conditioner import seeded_init


class LearnedChannelPrior(nn.Module):
    """A free per-channel embedding behind the conditioner's interface."""

    def __init__(
        self,
        num_channels: int,
        out_dim: int,
        gate_init: float = 0.0,
        init_std: float = 0.02,
    ) -> None:
        """Build the control.

        :param num_channels: Number of channels, one embedding row each.
        :param out_dim: Width of the prior; must match the backbone's site.
        :param gate_init: Initial gate; 0.0 starts identical to the naive model.
        :param init_std: Std of the embedding init, small so LayerNorm sees a signal
            but the model starts close to symmetric across channels.
        """
        super().__init__()
        if out_dim < 2:
            raise ValueError("out_dim must be at least 2 so the prior can be normalised.")
        self.out_dim = out_dim
        # Built under a fixed seed so the backbone constructed afterwards gets the same
        # init as in every other arm at the same training seed (see ontology_conditioner).
        with seeded_init():
            self.embedding = nn.Embedding(num_channels, out_dim)
            nn.init.normal_(self.embedding.weight, std=init_std)
            self.norm = nn.LayerNorm(out_dim)
        self.alpha = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """Return the gated prior for each channel.

        :param concept_ids: ``(N, R)`` ids. Only their row count and their ``-1`` mask
            are used; the content is deliberately ignored, that is the point.
        :return: ``(N, out_dim)`` prior, zero for channels with no concept at all.
        """
        n = concept_ids.shape[0]
        if n != self.embedding.num_embeddings:
            raise ValueError(
                f"LearnedChannelPrior has {self.embedding.num_embeddings} rows but got "
                f"{n} channels."
            )
        idx = torch.arange(n, device=concept_ids.device)
        prior = self.alpha * self.norm(self.embedding(idx))
        has_concept = (concept_ids >= 0).any(dim=-1, keepdim=True)
        return prior * has_concept

    def extra_repr(self) -> str:
        """Summarise the control for ``print(model)``."""
        return f"out_dim={self.out_dim}"
