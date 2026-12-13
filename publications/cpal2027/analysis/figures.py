"""Generate the manuscript figures directly from tables written by results.py."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from results import LABELS, OUT, PAPER

ink, muted, teal, ochre, light = "#122C40", "#435A6D", "#007B72", "#AD4728", "#D9E3E9"
plt.rcParams.update(
    {
        "font.family": ["Lato", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "font.size": 9.2,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "bold",
        "axes.titlesize": 10.4,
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
    for i, (p, title, units) in enumerate(
        zip(
            ax,
            ["Increase in area", "New simulations", "GIFT-Eval"],
            [
                "billion bits",
                "nats gained per observation",
                "nats gained per observation",
            ],
            strict=True,
        )
    ):
        p.set_ylim(-0.5, 10.5)
        p.set_yticks(y, labels=[LABELS[k] for k in g.index] if i == 0 else [])
        p.set_title(title, pad=15)
        p.text(
            0.5,
            1.018,
            units,
            transform=p.transAxes,
            ha="center",
            va="bottom",
            color=muted,
            fontsize=8.6,
        )
        p.set_axisbelow(True)
        p.grid(axis="x", color=light, linewidth=0.52)
        p.tick_params(axis="x", pad=4, labelsize=8.7)
        p.tick_params(axis="y", pad=6)
        p.axvline(0, color="#98A8B1", lw=0.8, zorder=1)
    ax[0].barh(y, g.area_change / 1000, height=0.52, color="#42647E", zorder=2)
    ax[0].set(xlim=(0, 2.85), xticks=[0, 0.8, 1.6, 2.4])
    ax[1].barh(y, g.own_gain, height=0.52, color=teal, zorder=2)
    ax[1].set(xlim=(0, 1.38), xticks=[0, 0.4, 0.8, 1.2])
    ax[2].set_xlim(-0.32, 0.48)
    ax[2].set_xticks([-0.2, 0, 0.2, 0.4])
    ax[2].hlines(y, g.q25, g.q75, color="#D37B53", lw=2.3, zorder=2)
    ax[2].scatter(g["median"], y, s=29, color=ochre, lw=0.6, edgecolor="white", zorder=3)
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
        "kdd_cup_2018": "KDD Cup",
        "loop_seattle": "Seattle traffic",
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
        ["#a83419", "#e68a5a", "#f7d8b7", "#f7f6f1", "#b2e0d9", "#3a9c92", "#005e59"],
    )
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 4.62))
    fig.subplots_adjust(left=0.18, right=0.998, top=0.815, bottom=0.132, wspace=0.55)
    for h, group in zip(ax, [list(labels)[:7], list(labels)[7:]], strict=True):
        y = 0
        h.set_xlim(0, 11)
        h.set_ylim(23, 0)
        h.set_yticks([])
        h.tick_params(labelbottom=False, labeltop=True, axis="x", pad=2)
        h.set_xticks(
            np.arange(11) + 0.5,
            [LABELS[x] for x in g.index],
            rotation=49,
            rotation_mode="anchor",
            ha="left",
            va="center",
            fontsize=8.5,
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
                vmin=-0.2,
                vmax=0.2,
                edgecolors="white",
                linewidth=0.48,
                antialiased=False,
            )
            h.text(
                -1.83,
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
    cbax = fig.add_axes([0.315, 0.061, 0.41, 0.026])
    cb = fig.colorbar(
        im,
        cax=cbax,
        orientation="horizontal",
        ticks=[-0.2, -0.1, 0, 0.1, 0.2],
        extend="both",
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, pad=2)
    for x, label, col, ha in [
        (-0.10, "Higher log loss", ochre, "right"),
        (1.10, "Lower log loss", teal, "left"),
    ]:
        cbax.text(
            x,
            0.5,
            label,
            color=col,
            ha=ha,
            va="center",
            transform=cbax.transAxes,
            fontsize=9.6,
            weight="bold",
        )
    export(fig, "frequencies")


if __name__ == "__main__":
    gain_plot()
    frequency_plot()
