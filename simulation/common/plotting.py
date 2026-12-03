"""
Consistent chart style for all simulations (slides + report).

Colours follow the ENTITY, never its rank: an agent or environment version
has the same colour in every figure. Palette: validated categorical slots
(blue / orange / aqua / violet) + grey for the random baseline.
Every series is also labelled directly, so identity never relies on colour.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import moving_average

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

COLORS = {
    "REINFORCE": "#257de0",     # blue
    "Q-learning": "#f47230",    # orange
    "Random": "#8c8c8c",        # neutral grey baseline (also dashed)
    "CartPole-v0": "#00b894",   # aqua
    "CartPole-v1": "#6a4ce2",   # violet
    "Copy": "#008a17",          # green   (Simulation 6, algorithmic task)
    "Reverse": "#ee7fac",       # magenta (Simulation 6, algorithmic task)
}
LINESTYLES = {"Random": (0, (4, 3))}


def color_of(name: str) -> str:
    for key, c in COLORS.items():
        if name.startswith(key):
            return c
    return INK_2


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.edgecolor": "#bdbdbd",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "lines.linewidth": 2.0,
    })


def _spread_labels(ys, min_gap):
    """Nudge label y-positions apart so direct labels never overlap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    return out


def direct_labels(ax, ends: dict):
    """ends: {label: (x_end, y_end)} -> text in ink just right of each line end."""
    if not ends:
        return
    y0, y1 = ax.get_ylim()
    names = list(ends)
    ys = _spread_labels([ends[n][1] for n in names], 0.06 * (y1 - y0))
    for n, y in zip(names, ys):
        ax.annotate(n, xy=(ends[n][0], y), xytext=(8, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9.5, color=INK, annotation_clip=False)


def plot_learning_curves(ax, curves: dict, window: int = 100, thresholds=(),
                         x_label="Episode", y_label=None, label_ends=True):
    """curves: {name: [returns_seed0, returns_seed1, ...]} -> mean +/- std band."""
    y_label = y_label or f"Return ({window}-episode moving average)"
    ends = {}
    for name, runs in curves.items():
        ma = np.vstack([moving_average(r, window) for r in runs])
        mean, std = ma.mean(axis=0), ma.std(axis=0)
        x = np.arange(1, len(mean) + 1)
        c = color_of(name)
        ax.plot(x, mean, color=c, ls=LINESTYLES.get(name, "-"), label=name)
        if len(runs) > 1:
            ax.fill_between(x, mean - std, mean + std, color=c, alpha=0.15, lw=0)
        ends[name] = (x[-1], mean[-1])
    for value, text in thresholds:
        ax.axhline(value, color=INK_2, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.annotate(text, xy=(0, value), xycoords=("axes fraction", "data"),
                    xytext=(4, 3), textcoords="offset points", fontsize=8.5, color=INK_2)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim(left=0)
    if label_ends:
        direct_labels(ax, ends)
    return ends


def save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
