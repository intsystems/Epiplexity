"""Reproduce the CPAL three-initialization comparison from the December archive."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from results import LABELS

PAPER = Path(__file__).resolve().parents[1]
ARCHIVE = PAPER.parents[1] / "experiments/episynth/prequential-production-20261217/measurements.csv"
BUDGETS = (1_999_872, 39_999_488)
COLORS = ("#1556b0", "#647286", "#bb682c")
MARKS = ("o", "s", "^")


def plot(source, output):
    d = pd.read_csv(source)
    keys = ["budget", "generator", "init_seed"]
    assert d.shape[0] == 66 and not d.duplicated(keys).any()
    assert set(d.generator) == set(LABELS) and set(d.budget) == set(BUDGETS)
    assert set(d.init_seed) == {0, 1, 2}
    assert d.groupby(["generator", "budget"]).size().eq(3).all()
    assert d.groupby("init_seed").initial_weights_sha256.nunique().eq(1).all()
    d["kl_mnats"] = d["kl_mbits"] * np.log(2)
    cols = ("area_ema_mnats", "kl_mnats", "crps_geo")
    assert np.isfinite(d[list(cols)]).all().all() and (d[list(cols)] > 0).all().all()
    order = (
        d[d.budget.eq(BUDGETS[1])].groupby("generator").area_ema_mnats.mean()
        .sort_values(ascending=False).index.tolist()
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "text.color": "#303842", "axes.labelcolor": "#303842",
        "xtick.color": "#525b66", "ytick.color": "#303842", "axes.edgecolor": "#8b96a4",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    })
    fig, grid = plt.subplots(2, 3, figsize=(7.1, 4.65))
    fig.subplots_adjust(left=.168, right=.985, bottom=.14, top=.91, wspace=.28, hspace=.45)
    titles = ["Prequential area", "Requential KL", "Relative CRPS"]
    unit = {
        (0, 0): ("log", (8, 155), [10, 30, 100], "Million nats (log scale)"),
        (0, 1): ("log", (5.5, 9.6), [6, 7, 8, 9], "Million nats (log scale)"),
        (1, 0): ("log", (29, 2500), [30, 100, 300, 1000], "Million nats (log scale)"),
        (1, 1): ("log", (5.5, 155), [6, 15, 40, 100], "Million nats (log scale)"),
    }
    y = np.arange(len(order))
    for j, title in enumerate(titles):
        grid[0, j].set_title(title, fontsize=9, weight="semibold", loc="left", pad=6)
    for row, b in enumerate(BUDGETS):
        s = d[d.budget.eq(b)]
        for col, field in enumerate(cols):
            ax = grid[row, col]
            ax.set_ylim(len(order)-.45, -.55)
            ax.set_yticks(y, [LABELS[g] for g in order] if col == 0 else [])
            ax.tick_params(axis="y", length=0, pad=5, labelsize=8)
            ax.tick_params(axis="x", labelsize=7.6, length=2.2, pad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e3e9ee", lw=.65)
            if col < 2:
                scale, lim, ticks, label = unit[row, col]
            else:
                scale, lim, ticks, label = "linear", (.59, 2.06), [.6, 1., 1.4, 1.8, 2.], "Lower is better"
                ax.axvline(1., color="#7d8893", lw=.8, ls=(0, (3, 2)))
            ax.set_xscale(scale)
            ax.set_xlim(lim)
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            ax.set_xlabel(label, fontsize=7.5, labelpad=5)
            for yi in y:
                if yi % 2 == 0:
                    ax.axhspan(yi-.5, yi+.5, color="#f4f6f8", lw=0, zorder=0)
            for seed, color, mark in zip((0, 1, 2), COLORS, MARKS, strict=True):
                x = s[s.init_seed.eq(seed)].set_index("generator").loc[order, field]
                ax.scatter(x, y+(seed-1)*.245, color=color, marker=mark,
                           s=12, lw=.25, edgecolor="white", zorder=3)
        bb = grid[row, 0].get_position()
        fig.text(.017, (bb.y0+bb.y1)/2, "2M windows" if row == 0 else "40M windows",
                 fontsize=8.5, weight="semibold", rotation=90, va="center", ha="center")
    handles = [
        Line2D([], [], marker=m, color=c, ls="none", markersize=4.5, label=f"Seed {i}")
        for i, (m, c) in enumerate(zip(MARKS, COLORS, strict=True))
    ]
    handles.append(Line2D([], [], color="#7d8893", lw=.8, ls=(0, (3, 2)), label="Seasonal naïve"))
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False, fontsize=8)
    fig.savefig(output, bbox_inches="tight", pad_inches=.025,
                metadata={"Title":"Replication across three initializations", "Author":"",
                          "CreationDate":None,"ModDate":None})
    plt.close(fig)
    print("Verified 66 unique generator-budget-initialization rows with both information measures.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ARCHIVE)
    p.add_argument("--output", type=Path, default=PAPER / "figures/replication.pdf")
    args = p.parse_args()
    plot(args.data, args.output)
