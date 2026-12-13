"""Render the supplement's table and vector figure from the experiment CSVs."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parent / "data"


def rows(stem):
    with (DATA / f"{stem}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table():
    lines = [
        r"\begin{tabular}{@{}rrrccccc@{}}",
        r"\toprule",
        r"&&&\multicolumn{3}{c}{Sign error}&\multicolumn{2}{c}{Excess CRPS}\\",
        r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
        r"$m$ & Length & Errors & Exact & MC & 95\% interval & Exact & MC $\pm$ SE\\",
        r"\midrule",
    ]
    for row in rows("pilot"):
        if int(row["pairs"]) not in [0, 1, 2, 4, 8, 16, 32]:
            continue

        def fmt(key, row=row):
            return f"{float(row[key]):.6f}"

        lines.append(
            " & ".join(
                [
                    row["pairs"],
                    row["length"],
                    f"{int(row['wrong']):,}",
                    fmt("error_theory"),
                    fmt("error_mc"),
                    f"[{fmt('error_lo')}, {fmt('error_hi')}]",
                    fmt("excess_theory"),
                    fmt("excess_mc") + r" $\pm$ " + fmt("excess_se"),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / "pilot_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def article_tables():
    lines = [
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"$N$ & Updates & Exact $\overline A_N$ & MC $\pm$ SE & $\overline A_N/\sqrt{N}$ \\",
        r"\midrule",
    ]
    for z in rows("sparse_updates"):
        if int(z["updates"]) in (8, 32, 128, 512, 1024):
            lines.append(
                f"{int(z['windows']):,} & {int(z['updates']):,} & {float(z['exact_area']):.2f} & "
                + rf"{float(z['mc_area']):.2f} $\pm$ {float(z['mc_se']):.2f} & {float(z['exact_ratio']):.4f} \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / "growth_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{MSE gain} & \multicolumn{2}{c}{CRPS}\\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Selected set & Cost & Exact & MC $\pm$ SE & Exact & MC $\pm$ SE \\",
        r"\midrule",
    ]
    for z in rows("mechanisms"):
        if z["subset"] == "000111":
            lines.append(r"\midrule")
        idx = ", ".join(str(i) for i, c in enumerate(z["subset"], 1) if c == "1")
        label = r"$\{" + idx + r"\}$" if idx else r"$\varnothing$"
        entries = [label, z["cost"]]
        for metric in ("gain", "crps"):
            entries.extend(
                [
                    f"{float(z[metric + '_theory']):.3f}",
                    rf"{float(z[metric + '_mc']):.3f} $\pm$ {float(z[metric + '_se']):.3f}",
                ]
            )
        lines.append(" & ".join(entries) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / "mechanisms_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure():
    mpl.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#A7B6C2",
            "axes.linewidth": 0.7,
            "text.color": "#20384C",
            "axes.labelcolor": "#20384C",
            "xtick.color": "#344D60",
            "ytick.color": "#344D60",
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(7.22, 2.88))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.205, top=0.77, wspace=0.29)
    colors = ["#154E7B", "#008070", "#B34714"]
    signals = [0.30, 0.60, 0.85]
    panels = [
        ("histories", "error", "A   Probability of a wrong sign"),
        ("next_step", "excess", "B   Next-step CRPS regret"),
    ]
    for ax, (dataset, quantity, title) in zip(axs, panels, strict=True):
        data = rows(dataset)
        ax.set_title(title, loc="left", fontsize=9.7, pad=9, fontweight="bold")
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#DCE4E9", lw=0.7)
        for color, a, marker in zip(colors, signals, ["o", "s", "^"], strict=True):
            group = [r for r in data if int(r["lag"]) == 32 and float(r["a"]) == a]
            ms = sorted({int(r["pairs"]) for r in group})

            def values(key, group=group, ms=ms):
                return np.array(
                    [np.mean([float(r[key]) for r in group if int(r["pairs"]) == m]) for m in ms]
                )

            expected = values(quantity + "_theory")
            measured = values(quantity + "_mc")
            ax.plot(np.log2(1 + np.array(ms)), expected, color=color, lw=1.5)
            ax.plot(
                np.log2(1 + np.array(ms)),
                measured,
                linestyle="none",
                marker=marker,
                ms=4.25,
                mfc="white",
                mec=color,
                mew=1.2,
            )
        ax.set_xticks(np.log2(1 + np.array(ms)), labels=[str(m) for m in ms])
        ax.tick_params(length=3, pad=3)
        ax.set_yticks(np.arange(0, 0.51, 0.1))
        ax.set_ylim(-0.023, 0.54)
        ax.set_xlabel(r"Observed lag pairs  $m$", labelpad=5)
    legend = [
        Line2D(
            [],
            [],
            marker=marker,
            ms=4.8,
            mfc="white",
            mec=color,
            mew=1.2,
            color=color,
            label=rf"$a = {a:.2f}$",
        )
        for color, a, marker in zip(colors, signals, ["o", "s", "^"], strict=True)
    ]
    fig.legend(
        handles=legend,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        columnspacing=2.4,
    )
    fig.savefig(DATA / "identification.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    table()
    article_tables()
    figure()
