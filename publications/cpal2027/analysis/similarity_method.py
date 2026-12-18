"""Render the pre-forecast M4 history and the exact catch22 nearest-neighbor example."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import FormatStrFormatter
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1e2b34", "#4a5963", "#e2e7e9"
REAL = "#324f69"
STYLE = {"ets": ("#a1482b", "o"), "sde": ("#0b7067", "s")}


def normalized(x):
    x = np.asarray(x)
    assert np.isfinite(x).all() and x.std() > 0
    return (x - x.mean()) / x.std()


def verify(data):
    """Recompute each displayed distance from the frozen, full 22-vectors."""
    mu = np.asarray(data["provenance"]["scaler"]["mean"])
    sig = np.asarray(data["provenance"]["scaler"]["sd"])
    anchor = (np.asarray(data["real"]["features"]) - mu) / sig / np.sqrt(22)
    for bank in data["banks"]:
        assert [r["rank"] for r in bank["nearest"]] == list(range(1, 13))
        features = np.array([r["features"] for r in bank["nearest"]])
        provided = np.array([r["distance"] for r in bank["nearest"]])
        replay = np.linalg.norm((features - mu) / sig / np.sqrt(22) - anchor, axis=1)
        np.testing.assert_allclose(replay, provided, rtol=3e-15, atol=3e-15)
        assert np.all(np.diff(provided) >= 0)
        assert len(bank["fifth_neighbor_values"]) == len(data["real"]["values"]) == 128


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for k in ("bottom", "left"):
        ax.spines[k].set(color=MUTED, linewidth=.55)
    ax.tick_params(
        axis="both", color=MUTED, labelcolor=MUTED, labelsize=7.6,
        width=.55, length=2.5, pad=2.8,
    )
    ax.set_axisbelow(True)


def draw(png=None):
    font = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": font, "font.size": 8.3, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
    })

    data = json.loads((PAPER / "data/method-example.json").read_text())
    verify(data)
    length = data["length"]
    real = data["real"]
    banks = data["banks"]
    fig = plt.figure(figsize=(6.14, 2.36), layout=None)
    fig.text(.062, .927, "a", weight="bold", fontsize=10.7, va="center")
    fig.text(.087, .927, "Matched windows", weight="bold", fontsize=9.8, va="center")
    fig.text(.565, .927, "b", weight="bold", fontsize=10.7, va="center")
    fig.text(.593, .927, "Nearest synthetic neighbors", weight="bold", fontsize=9.8, va="center")

    traces = [(real["name"], REAL, normalized(real["values"]))]
    traces += [(b["name"], STYLE[b["id"]][0], normalized(b["fifth_neighbor_values"])) for b in banks]
    lim = 1.05 * max(np.max(np.abs(y)) for _, _, y in traces)
    left = fig.add_gridspec(3, 1, left=.086, right=.475, top=.862, bottom=.190, hspace=.20)
    for i, (name, color, y) in enumerate(traces):
        ax = fig.add_subplot(left[i])
        axes_style(ax)
        ax.set(xlim=(1, length), ylim=(-lim, lim))
        ax.axhline(0, zorder=1, lw=.55, color=GRID)
        ax.plot(np.arange(1, length + 1), y, color=color, lw=1.1, zorder=2)
        ax.set_yticks([-2, 0, 2] if lim < 4.4 else [-4, 0, 4])
        ax.tick_params(axis="y", length=2, labelsize=6.7, pad=2.4)
        ax.text(
            .006, .963, name, color=color, fontsize=7.75, weight="bold", va="top",
            transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="none", pad=.7),
        )
        if i == 2:
            ax.set_xticks([1, 32, 64, 96, length])
            ax.set_xlabel("Position in window", labelpad=2.5)
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
    fig.text(.023, .525, "Standardized value", va="center", rotation="vertical", fontsize=8.3)

    ax = fig.add_axes([.610, .19, .367, .672])
    axes_style(ax)
    ax.set(xlim=(.77, 12.28), ylim=(.200, .461), xticks=[1, 3, 5, 7, 9, 12])
    ax.set_xlabel("Neighbor rank", labelpad=2.5)
    ax.set_ylabel("catch22 distance", labelpad=3.1)
    ax.set_yticks([.20, .25, .30, .35, .40, .45])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color=GRID, lw=.55)
    ax.axvline(5, color="#a7b6bd", lw=.78, ls=(0, (2.5, 2)), zorder=1)
    for b in banks:
        color, marker = STYLE[b["id"]]
        d = [point["distance"] for point in b["nearest"]]
        ax.plot(
            np.arange(1, 13), d, color=color, lw=1.15, marker=marker, ms=3.45,
            mfc="white", mew=.90, zorder=3,
        )
        ax.plot(5, d[4], marker=marker, ms=5.5, mfc=color, mec="white", mew=.72, zorder=4)
        ax.annotate(
            f"{d[4]:.3f}", (5, d[4]), xytext=(0, 6.5), textcoords="offset points",
            ha="center", va="bottom", color=color, fontweight="bold", fontsize=7.4,
            bbox=dict(facecolor="white", edgecolor="none", pad=.35), zorder=5,
        )
        ax.text(
            11.82, d[-1] + .010, b["name"], ha="right", va="bottom",
            color=color, fontsize=7.3, weight="semibold",
        )
    fig.savefig(PAPER / "figures/similarity-method.pdf", metadata={
        "Title": "Fifth-neighbor distances from one observed time series",
        "Author": "", "CreationDate": None, "ModDate": None,
    })
    if png is not None:
        fig.savefig(png, dpi=250, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, help="also save the figure as a PNG")
    draw(parser.parse_args().png)
