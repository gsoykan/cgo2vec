"""The method figure of the README: how an ontology vector reaches a forecasting model.

Top row, the ontology branch: CGO, its frozen embeddings, the channel mapping and the gated
prior (src/models/components/ontology_conditioner.py). Middle row, the data branch: the
channels, their learned representation, the backbone and the forecast. Bottom strip, the
four arms, which differ only in the vectors a channel gets.

    uv run python scripts/plot_method.py docs/figures/method.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/method.png")
INK, MUTED, EDGE = "#1b2a23", "#5f5d58", "#d6d4ce"
GREEN, GREEN_BG, SAND_BG = "#2e7050", "#e9f1ec", "#f3f2ee"
GOLD, GOLD_BG, BLUE = "#b87e32", "#f6eee4", "#6b8cbe"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})

fig, ax = plt.subplots(figsize=(12, 5.35), facecolor="white")
ax.set_xlim(0, 120)
ax.set_ylim(0, 53.5)
ax.set_aspect("equal")
ax.set_axis_off()


def box(x, y, w, h, title, lines, edge=EDGE, face="white", title_color=INK):
    """A rounded box with a bold title and small centred lines below it."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec=edge, lw=1.2
        )
    )
    top = y + h - 2.9
    ax.text(x + w / 2, top, title, ha="center", va="center", color=title_color, fontsize=11.5,
            fontweight="bold")  # fmt: skip
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 3.1 - 2.5 * i, line, ha="center", va="center", color=MUTED,
                fontsize=9.2)  # fmt: skip


def arrow(x0, y0, x1, y1, color=INK):
    """A straight arrow between two points."""
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5, "shrinkA": 0,
                            "shrinkB": 0, "mutation_scale": 13})  # fmt: skip


# ontology branch
Y, H = 37, 13.5
box(
    1,
    Y,
    24,
    H,
    "Greenhouse ontology",
    ["Common Greenhouse", "Ontology (CGO)"],
    GREEN,
    GREEN_BG,
    GREEN,
)
box(
    31,
    Y,
    24,
    H,
    "Concept vectors",
    ["RDF2Vec, OWL2Vec*", "frozen, never trained"],
    GREEN,
    GREEN_BG,
    GREEN,
)
box(61, Y, 27, H, "Channel mapping",
    ["air temperature:", "Temperature, GreenhouseAir,", "HeatingPipe"], GREEN, GREEN_BG, GREEN)  # fmt: skip
box(94, Y, 25, H, "Gated prior", ["one vector per channel,", "projected and scaled by", "a gate that starts at 0"],
    GREEN, GREEN_BG, GREEN)  # fmt: skip
for a, b in ((25, 31), (55, 61), (88, 94)):
    arrow(a + 0.4, Y + H / 2, b - 0.4, Y + H / 2, GREEN)

# data branch
y, h = 15.6, 13.8
box(1, y, 24, h, "Greenhouse data", ["22 channels, last 16 h"], EDGE, SAND_BG)
t = np.linspace(0, 1, 80)
for k, c in enumerate((INK, GREEN, BLUE)):
    ax.plot(
        4 + 18 * t,
        y + 3.6 - 1.1 * k + 0.55 * np.sin(2 * np.pi * (1.3 + 0.5 * k) * t + k),
        color=c,
        lw=1.3,
    )
box(
    31,
    y,
    24,
    h,
    "Channel representation",
    ["learned by the model,", "one per channel"],
    EDGE,
    SAND_BG,
)
CX, CY = 61.5, y + h / 2
ax.add_patch(Circle((CX, CY), 2.1, fc="white", ec=GREEN, lw=1.6))
ax.text(CX, CY - 0.1, "+", ha="center", va="center", color=GREEN, fontsize=17, fontweight="bold")
box(
    68,
    y,
    23,
    h,
    "Forecasting model",
    ["iTransformer, TimeXer,", "PatchTST, DLinear,", "GRU, Linear"],
    EDGE,
    SAND_BG,
)
box(
    97,
    y,
    22,
    h,
    "Next 8 hours",
    ["air temperature,", "vapour pressure,", "CO\u2082"],
    GOLD,
    GOLD_BG,
    GOLD,
)
arrow(25.4, CY, 30.6, CY)
arrow(55.4, CY, CX - 2.5, CY)
arrow(CX + 2.5, CY, 67.6, CY)
arrow(91.4, CY, 96.6, CY)
# the prior enters at the sum
ax.plot([106.5, 106.5, CX], [Y - 0.4, 33, 33], color=GREEN, lw=1.5, solid_joinstyle="round")
arrow(CX, 33, CX, CY + 2.5, GREEN)

# the four arms
ax.text(1, 11.2, "Four arms, same model and training. Only the vector given to each channel changes:",
        color=INK, fontsize=10.2, va="center")  # fmt: skip
ARMS = [
    ("Naive", "no vector", MUTED),
    ("Random", "a random vector per concept", MUTED),
    ("Shuffled", "CGO vectors on the wrong channels", MUTED),
    ("CGO", "CGO vectors on the right channels", GREEN),
]
w = 28.4
for i, (name, desc, c) in enumerate(ARMS):
    x = 1 + i * (w + 1.47)
    ax.add_patch(
        FancyBboxPatch((x, 1.2), w, 7.4, boxstyle="round,pad=0,rounding_size=1.0", lw=1.2,
                       fc=GREEN_BG if name == "CGO" else "white", ec=c if name == "CGO" else EDGE)
    )  # fmt: skip
    ax.text(x + w / 2, 6.2, name, ha="center", va="center", color=c if name == "CGO" else INK,
            fontsize=10.8, fontweight="bold")  # fmt: skip
    ax.text(x + w / 2, 3.4, desc, ha="center", va="center", color=MUTED, fontsize=9)

fig.savefig(OUT, dpi=190, bbox_inches="tight", pad_inches=0.08, facecolor="white")
print("saved", OUT)
