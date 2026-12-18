"""Generate the manuscript figures directly from tables written by results.py."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from results import LABELS, OUT, PAPER

# Match the blue, gray and orange used in publications/article/make_plots.py.
blue, gray, orange = "#1556b0", "#8b96a4", "#bb682c"
ink, muted, light = "#303842", "#525b66", "#e3e9ee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 9.2,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "semibold",
        "axes.titlesize": 9.0,
        "axes.linewidth": 0.6,
        "xtick.color": muted,
        "ytick.color": ink,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.spines.bottom": False,
    }
)


def export(fig, name):
    fig.savefig(
        PAPER / "figures" / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None, "Creator": None},
    )
    plt.close(fig)


def gain_plot():
    g = pd.read_csv(OUT / "generators.csv", index_col=0)
    y = np.arange(len(g))[::-1]
    fig, ax = plt.subplots(
        1, 3, figsize=(6.95, 2.52), gridspec_kw={"width_ratios": [1, 1.05, 1.24]}
    )
    fig.subplots_adjust(left=0.14, bottom=0.152, right=0.99, top=0.81, wspace=0.24)
    titles = ["Prequential area", "Synthetic test data", "GIFT-Eval"]
    units = ["Change (billion nats)", "Log-loss reduction (nats/obs.)",
             "Log-loss reduction (nats/obs.)"]
    for i, (p, title, unit) in enumerate(zip(ax, titles, units, strict=True)):
        p.set_ylim(-0.55, 10.55)
        p.set_yticks(y, labels=[LABELS[k] for k in g.index] if i == 0 else [])
        p.set_title(title, pad=7, loc="left")
        p.text(-0.06, 1.059, "(" + "abc"[i] + ")", transform=p.transAxes,
               ha="right", va="baseline", fontsize=8, weight="semibold")
        p.set_xlabel(unit, labelpad=6, fontsize=8)
        p.set_axisbelow(True)
        p.grid(axis="x", color=light, linewidth=0.55)
        p.tick_params(axis="x", pad=4, labelsize=8)
        p.tick_params(axis="y", pad=6, labelsize=8.5)
        p.axvline(0, color=gray, lw=0.65, zorder=1)
        p.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    for p, data in zip(ax[:2], [g.area_change / 1000, g.own_gain], strict=True):
        p.hlines(y, 0, data, color=gray, lw=1.05, zorder=2)
        p.scatter(data, y, s=16, color=blue, lw=0, zorder=3)
    ax[0].set(xlim=(-0.025, 1.98), xticks=[0, 0.5, 1.0, 1.5])
    ax[1].set(xlim=(-0.02, 1.38), xticks=[0, 0.4, 0.8, 1.2])
    ax[2].set(xlim=(-0.32, 0.48), xticks=[-0.2, 0, 0.2, 0.4])
    ax[2].axvspan(-.32, 0, color="#fbf0e9", lw=0, zorder=0)
    ax[2].axvline(0, color=muted, lw=.85, ls=(0, (3, 2)), zorder=2)
    ax[2].hlines(y, g.q25, g.q75, color=gray, lw=1.25, zorder=3)
    median_colors = [orange if v < 0 else blue for v in g["median"]]
    ax[2].scatter(g["median"], y, s=22, c=median_colors, lw=.7,
                   edgecolor="white", zorder=4)
    export(fig, "progress")


def frequency_plot():
    g = pd.read_csv(OUT / "generators.csv", index_col=0)
    a = pd.read_csv(OUT / "tasks.csv")
    labels = {
        "bitbrains_fast_storage": "Bitbrains FS",
        "bitbrains_rnd": "Bitbrains RND",
        "bizitobs_l2c": "BizITObs L2C",
        "electricity": "Electricity",
        "ett1": "ETT1",
        "ett2": "ETT2",
        "jena_weather": "Jena weather",
        "hierarchical_sales": "Sales",
        "kdd_cup_2018": "KDD air quality",
        "loop_seattle": "Seattle loop",
        "m_dense": "M-Dense",
        "saugeen": "Saugeen",
        "solar": "Solar",
        "sz_taxi": "Shenzhen taxi",
        "us_births": "US births",
    }
    names = {
        "5T": "5m",
        "10T": "10m",
        "15T": "15m",
        "H": "1h",
        "D": "1d",
        "W": "1w",
        "M": "1mo",
    }
    counts = a.groupby("dataset").frequency.nunique()
    assert set(counts[counts > 1].index) == set(labels)
    cmap = LinearSegmentedColormap.from_list(
        "gain",
        [orange, "#e7b894", "#f6f6f4", "#a8c4e6", blue],
    )
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 4.62))
    fig.subplots_adjust(left=0.18, right=0.998, top=0.815, bottom=0.132, wspace=0.55)
    for h, group in zip(ax, [list(labels)[:7], list(labels)[7:]], strict=True):
        y = 0
        h.set_xlim(0, 11)
        h.set_ylim(23, 0)
        assert len(g) == 11
        h.set_yticks([])
        h.tick_params(labelbottom=False, labeltop=True, axis="x", pad=2)
        h.set_xticks(
            np.arange(len(g)) + 0.5,
            [LABELS[x] for x in g.index],
            rotation=52,
            rotation_mode="anchor",
            ha="left",
            va="center",
            fontsize=8,
        )
        for k in group:
            data = a.loc[a.dataset == k].pivot(
                index="frequency", columns="generator", values="gain"
            )
            freq = [f for f in names if f in data.index]
            assert len(freq) == len(data)
            z = data.loc[freq, g.index].to_numpy()
            im = h.pcolormesh(
                np.arange(12),
                y + np.arange(len(freq) + 1),
                z,
                cmap=cmap,
                norm=TwoSlopeNorm(vmin=-0.2, vcenter=0, vmax=0.2),
                edgecolors="white",
                linewidth=0.48,
                antialiased=False,
            )
            h.text(
                -1.56,
                y + len(freq) / 2,
                labels[k],
                ha="right",
                va="center",
                fontsize=8.6,
                color=ink,
            )
            for i, f in enumerate(freq):
                h.text(
                    -0.18,
                    y + i + 0.5,
                    names[f],
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=muted,
                )
            y += len(freq) + (2 / (len(group) - 1))
        assert abs(y - 2 / (len(group) - 1) - 23) < 0.001
    cbax = fig.add_axes([0.298, 0.068, 0.49, 0.024])
    cb = fig.colorbar(
        im, cax=cbax, orientation="horizontal",
        ticks=[-0.2, -0.1, 0, 0.1, 0.2], extend="both",
    )
    cb.ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:+.1f}".replace("-", "−"))
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, pad=2)
    cb.ax.set_xlabel("Log-loss reduction (nats/obs.)", labelpad=4, fontsize=8)
    export(fig, "frequencies")


if __name__ == "__main__":
    gain_plot()
    frequency_plot()
