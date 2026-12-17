"""Rebuild publication plots from the two summary tables."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyse import HERE, NAMES, D
from matplotlib.lines import Line2D

INK = "#183650"
GREEN = "#00786D"
BLUE = "#517598"
RED = "#B64A23"
MUTED = "#576F83"
mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#BBC9D3",
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".png"), dpi=180)
    plt.close(fig)


def results(prefix=""):
    t = pd.read_csv(D / (prefix + "summary.csv"))
    return t.query("subset=='all' and block==0 and score=='crps'").set_index(["series", "measure"])


def compare():
    t = results()
    alt = results("percentile_")
    for percent in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(9.55, 3.62), sharey=True)
        fig.subplots_adjust(left=0.172, right=0.993, top=0.752, bottom=0.19, wspace=0.10)
        for i, ax in enumerate(axes, 1):
            ax.grid(axis="x", color="#DBE5EB", lw=0.75)
            ax.set_axisbelow(True)
            ax.set_yticks(range(5), list(NAMES.values()), fontsize=11.5)
            ax.set_ylim(4.54, -0.55)
            ax.set_xlim((-0.115, 0.615) if percent else (-0.276, 0.65))
            ax.set_xticks(np.arange(0 if percent else -0.1, 0.51, 0.1))
            ax.axvline(0, lw=1, c="#8FA4B1")
            ax.set_title(("2M" if i == 1 else "40M") + " training windows", pad=10)
            ax.tick_params(pad=6)
            for j, key in enumerate(NAMES):
                x = t.loc[i, key].mean_rho
                y = alt.loc[i, key].mean_rho if percent else t.loc[i, key].other_mean
                c = RED if percent else BLUE
                ax.plot([x, y], [j, j], color="#9BB1BE", lw=2, zorder=2)
                for a, b, color, marker in [(x, y, GREEN, "o"), (y, x, c, "D")]:
                    ax.scatter(
                        a,
                        j,
                        s=62 if marker == "o" else 46,
                        marker=marker,
                        c=color,
                        edgecolor="white",
                        lw=0.8,
                        zorder=4,
                    )
                    ax.annotate(
                        f"{a:.3f}".replace("-", "−"),
                        (a, j),
                        xytext=(7 if a > b else -7, 0),
                        textcoords="offset points",
                        color=color,
                        fontsize=10,
                        va="center",
                        ha="left" if a > b else "right",
                    )
        labels = (
            ["Standardized features", "Percentile features"]
            if percent
            else ["Target configuration", "Control from other families"]
        )
        marks = [
            Line2D([], [], ls="", marker=m, color=c, ms=7)
            for m, c in [("o", GREEN), ("D", RED if percent else BLUE)]
        ]
        fig.legend(marks, labels, loc="upper center", ncol=2, frameon=False, handlelength=0.9)
        fig.text(
            0.58,
            0.034,
            "Mean within-configuration Spearman correlation with relative CRPS",
            ha="center",
            fontsize=10.5,
            color=MUTED,
        )
        save(fig, "scaling" if percent else "matched")


def distributions():
    t = pd.read_csv(D / "by_task.csv").query("score=='crps' and series==2 and block==0")
    fig, ax = plt.subplots(figsize=(9.55, 3.85))
    fig.subplots_adjust(left=0.174, right=0.982, top=0.885, bottom=0.18)
    ax.grid(axis="x", c="#DBE5EB")
    ax.set_axisbelow(True)
    ax.axvline(0, lw=1.1, c=MUTED)
    ax.set_ylim(4.5, -0.56)
    ax.set_yticks(range(5), list(NAMES.values()))
    ax.tick_params(pad=6)
    ax.set_xlim(-0.95, 1.02)
    ax.set_xticks(np.arange(-0.8, 1.01, 0.2))
    ax.set_xlabel("Spearman correlation across 11 generators at 40M windows", labelpad=7)
    for j, key in enumerate(NAMES):
        a = t.loc[t.measure == key, "rho"].values
        for q in np.unique(np.round(a / 0.041)):
            r = a[np.round(a / 0.041) == q]
            y = np.arange(len(r)) - (len(r) - 1) / 2
            ax.scatter(
                r,
                j + y * min(0.105, 0.66 / len(r)),
                s=19,
                c=[GREEN if v > 1e-10 else RED if v < -1e-10 else MUTED for v in r],
                alpha=0.82,
                edgecolor="white",
                lw=0.35,
            )
        ax.vlines(np.median(a), j - 0.39, j + 0.39, lw=2.2, color=INK)
    fig.text(
        0.575,
        0.936,
        "One dot per GIFT-Eval configuration    /    Dark vertical marks show medians",
        ha="center",
        color=MUTED,
    )
    save(fig, "tasks")


if __name__ == "__main__":
    compare()
    distributions()
