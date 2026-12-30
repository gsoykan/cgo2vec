"""Side-by-side 2D t-SNE of the embedding methods, coloured by CGO category.

Port of the feasibility spike's ``06_visualize_compare.py``, taking categories
from the Stage A registry + hierarchy instead of re-parsing the ontology.
"""

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

DEFAULT_ANNOTATE = [
    "AirHeater",
    "Boiler",
    "CoolingSystem",
    "AbsoluteHumidity",
    "CO2",
    "Greenhouse",
    "Altitude",
    "TemperatureSensor",
    "AirBlower",
    "Crop",
]

_KIND_LABEL = {
    "object_property": "· ObjectProperty",
    "data_property": "· DataProperty",
    "individual": "· Individual",
    "annotation_property": "· AnnotationProperty",
}


def _category_fn(registry: pd.DataFrame, hierarchy: pd.DataFrame):
    """Build ``iri -> top-level category`` (root class name, or a kind label)."""
    kind_of = dict(zip(registry["iri"], registry["kind"], strict=False))
    parents: dict[str, list[str]] = {}
    for child, parent in zip(hierarchy["child"], hierarchy["parent"], strict=False):
        parents.setdefault(child, []).append(parent)

    def local(iri: str) -> str:
        return iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]

    def root(iri: str) -> str:
        seen, cur = set(), iri
        while cur not in seen:
            seen.add(cur)
            ups = [p for p in parents.get(cur, []) if p not in seen]
            if not ups:
                break
            cur = sorted(ups)[0]
        return cur

    def category(iri: str) -> str:
        kind = kind_of.get(iri, "class")
        return _KIND_LABEL[kind] if kind in _KIND_LABEL else local(root(iri))

    return category


def render_tsne(
    methods: dict[str, dict[str, Any]],
    registry: pd.DataFrame,
    hierarchy: pd.DataFrame,
    output_path: str,
    namespace: str,
    *,
    annotate: list[str] | None = None,
    perplexity: int = 30,
    seed: int = 42,
) -> str:
    """Render the side-by-side t-SNE figure to ``output_path`` (PNG).

    :return: The path written.
    """
    annotate = annotate or DEFAULT_ANNOTATE
    category = _category_fn(registry, hierarchy)
    titles = {"rdf2vec": "pyRDF2Vec (official)", "owl2vec": "OWL2Vec* (official)"}

    percat = {m: [category(e) for e in model["entities"]] for m, model in methods.items()}
    all_cats = [c for cats in percat.values() for c in cats]
    top = [c for c, _ in Counter(all_cats).most_common(11)]
    labels = sorted({(c if c in top else "Other") for c in all_cats})
    palette = plt.cm.tab20(np.linspace(0, 1, len(labels)))
    colmap = {label: palette[i] for i, label in enumerate(labels)}

    fig, axs = plt.subplots(1, len(methods), figsize=(9 * len(methods), 9), squeeze=False)
    for ax, (method, model) in zip(axs[0], methods.items(), strict=False):
        X = model["X"]
        perp = min(perplexity, max(5, X.shape[0] - 1))
        Xt = TSNE(
            n_components=2, perplexity=perp, init="pca", random_state=seed, learning_rate="auto"
        ).fit_transform(X)
        cats = [c if c in top else "Other" for c in percat[method]]
        ax.scatter(
            Xt[:, 0],
            Xt[:, 1],
            c=[colmap[c] for c in cats],
            s=20,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.3,
        )
        idx = model["idx"]
        for name in annotate:
            iri = namespace + name
            if iri in idx:
                x, y = Xt[idx[iri]]
                ax.annotate(
                    name,
                    (x, y),
                    fontsize=8.5,
                    fontweight="bold",
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.set_title(
            f"{titles.get(method, method)} — t-SNE · {len(model['entities'])} entities",
            fontsize=13,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=colmap[label],
            markersize=9,
            label=label,
        )
        for label in labels
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "CGO embeddings — official tools compared, 2D t-SNE (colour = top-level CGO category)",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path
