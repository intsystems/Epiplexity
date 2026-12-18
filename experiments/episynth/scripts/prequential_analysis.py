"""Summarize paired initializations and resample whole generator families."""

import argparse
import itertools
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from v_information_transfer import LARGE, NAMES, SMALL

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AREA = "area_ema_mnats"
RAW = "area_raw_mnats"
REQ = "kl_mbits"
CRPS = "crps_geo"
CORRELATIONS = ["Spearman", "Kendall", "Pearson"]
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#333333")
SEEDS = (0, 1, 2)
BUDGETS = (SMALL, LARGE)
SHORT = {SMALL: "2M", LARGE: "40M"}


def correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute one set of coefficients per row, retaining ties from resampling."""

    def pearson(a, b):
        a, b = (v - v.mean(axis=1, keepdims=True) for v in (a, b))
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))

    i, j = np.triu_indices(x.shape[1], 1)
    u, v = (np.sign(a[:, i] - a[:, j]) for a in (x, y))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = pearson(rankdata(x, axis=1), rankdata(y, axis=1))
        tau = (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))
        return np.column_stack((rho, tau, pearson(x, y)))


def paired(root: Path) -> pd.DataFrame:
    from prequential_transfer import read, sha

    m = read(root / "manifest.json")
    path = Path(m["reference"])
    if sha(path) != m["reference_sha256"]:
        raise ValueError("requential archive changed")
    df = pair_records(read(root / "measurements.json"), read(path), root)
    tasks = []
    for row in df.itertuples():
        report = read(Path(row.checkpoint).parent / "evaluation.json")
        for t in report["tasks"]:
            tasks.append({**{k: v for k, v in t.items() if k != "metrics"}, **t["metrics"]})
    pd.DataFrame(tasks).to_csv(root / "per-task.csv", index=False)
    return df


def pair_records(measurements: list[dict], reference: list[dict], root: Path) -> pd.DataFrame:
    req = pd.DataFrame(
        [
            dict(
                generator=r["generator"],
                budget=r["real_windows"],
                init_seed=r["init_seed"],
                kl_mbits=r["estimated_kl_bits"] / 1e6,
                student_steps=r["student_steps"],
                requential_id=r["experiment_id"],
                requential_digest=r["initial_weights_sha256"],
            )
            for r in reference
        ]
    )
    training = pd.DataFrame(measurements).drop(columns="heldout")
    keys = ["generator", "budget", "init_seed"]
    df = training.merge(req, on=keys, validate="1:1", how="outer")
    expected = set(itertools.product(NAMES, BUDGETS, SEEDS))
    if (
        set(map(tuple, df[keys].values)) != expected
        or len(df) != len(expected)
        or not df.experiment_id.is_unique
        or not df.checkpoint_sha256.is_unique
        or not (df.initial_weights_sha256 == df.requential_digest).all()
        or not np.isfinite(df[[AREA, RAW, CRPS, REQ]]).all().all()
    ):
        raise ValueError("incomplete or incompatible paired grid")
    df["checkpoint"] = [str(root / "runs" / i / "ckpt_1.pt") for i in df.experiment_id]
    return df.sort_values(keys)


def article_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Repeat the article's exploratory exclusion with the original two names fixed."""
    rows = []
    subset = df[~df.generator.isin(["chaotic", "waveform"])]
    for budget, part in subset.groupby("budget"):
        tables = [
            part.pivot(index="generator", columns="init_seed", values=m).sort_index()
            for m in (AREA, CRPS)
        ]
        n = len(tables[0])
        draws = np.random.default_rng(42).integers(n, size=(10000, n))
        for seed in [*SEEDS, "mean"]:
            x, y = [(t.mean(axis=1) if seed == "mean" else t[seed]).to_numpy() for t in tables]
            rho = correlations(x[None, :], y[None, :])[0, 0]
            vals = correlations(x[draws], y[draws])[:, 0]
            low, high = np.nanquantile(vals, [0.025, 0.975])
            rows.append(
                dict(
                    budget=budget,
                    seed=str(seed),
                    families=n,
                    spearman=rho,
                    low=low,
                    high=high,
                    valid_bootstraps=np.isfinite(vals).sum(),
                )
            )
    return pd.DataFrame(rows)


def statistics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summary, dispersion, ranks, agreements, associations, leave_out = [], [], [], [], [], []
    for budget, part in df.groupby("budget"):
        matrices = {
            m: part.pivot(index="generator", columns="init_seed", values=m).sort_index()
            for m in (AREA, RAW, CRPS, REQ)
        }
        names = matrices[AREA].index
        n = len(names)
        draws = np.random.default_rng(42).integers(n, size=(10000, n))
        omit = np.array([np.delete(np.arange(n), i) for i in range(n)])
        for metric, table in matrices.items():
            context = dict(budget=budget, metric=metric)
            positions = table.rank(ascending=metric == CRPS)
            for name, values in table.iterrows():
                mean = values.mean()
                sd = values.std(ddof=1)
                summary.append(
                    dict(
                        **context,
                        generator=name,
                        **{f"seed{s}": values[s] for s in table},
                        mean=mean,
                        sd=sd,
                        cv=sd / abs(mean) if mean else np.nan,
                        minimum=values.min(),
                        maximum=values.max(),
                        relative_range=np.ptp(values.values) / abs(mean) if mean else np.nan,
                    )
                )
                pos = positions.loc[name]
                ranks.append(
                    dict(
                        **context,
                        generator=name,
                        **{f"rank{s}": pos[s] for s in table},
                        max_shift=pos.max() - pos.min(),
                        **{
                            f"shift{a}{b}": pos[b] - pos[a]
                            for a, b in itertools.combinations(table, 2)
                        },
                    )
                )
            within = np.sqrt(table.var(axis=1, ddof=1).mean())
            between = table.mean(axis=1).std(ddof=1)
            dispersion.append(
                dict(**context, within_sd=within, between_sd=between, ratio=within / between)
            )
            for a, b in itertools.combinations(table, 2):
                coeff = correlations(table[[a]].values.T, table[[b]].values.T)[0]
                agreements.append(
                    dict(**context, pair=f"{a}–{b}", spearman=coeff[0], kendall=coeff[1])
                )
            if metric == CRPS:
                continue
            for seed in [*table, "mean"]:
                x, y = [
                    (t.mean(axis=1) if seed == "mean" else t[seed]).to_numpy()
                    for t in (table, matrices[CRPS])
                ]
                exact = correlations(x[None, :], y[None, :])[0]
                samples = correlations(x[draws], y[draws])
                loo = correlations(x[omit], y[omit])
                for i, method in enumerate(CORRELATIONS):
                    meta = dict(**context, seed=str(seed), method=method)
                    low, high = np.nanquantile(samples[:, i], [0.025, 0.975])
                    associations.append(
                        dict(
                            **meta,
                            estimate=exact[i],
                            low=low,
                            high=high,
                            valid_bootstraps=np.isfinite(samples[:, i]).sum(),
                            loo_min=loo[:, i].min(),
                            loo_max=loo[:, i].max(),
                            influential=names[np.argmax(abs(loo[:, i] - exact[i]))],
                        )
                    )
                    leave_out.extend(
                        dict(**meta, omitted=name, estimate=value)
                        for name, value in zip(names, loo[:, i], strict=True)
                    )
    return {
        name: pd.DataFrame(rows)
        for name, rows in {
            "measurements": df,
            "article-subset": article_subset(df),
            "variation": summary,
            "dispersion": dispersion,
            "ranks": ranks,
            "agreement": agreements,
            "correlations": associations,
            "leave-one-out": leave_out,
        }.items()
    }


def save(fig, folder: Path, name: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def annotate(ax, groups: dict, spans: list) -> None:
    """Place labels in display coordinates outside markers and other labels."""
    from matplotlib.transforms import Bbox

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    scale = ax.figure.dpi / 72
    points = {g: ax.transData.transform(np.array(coords)) for g, coords in groups.items()}
    blocks = [
        Bbox.from_bounds(x - 6 * scale, y - 6 * scale, 12 * scale, 12 * scale)
        for coords in points.values()
        for x, y in coords
    ]
    for span in spans:
        blocks.append(Bbox.from_extents(*ax.transData.transform(span).ravel()).padded(3 * scale))
    baseline = ax.transData.transform((1, 1))[1]
    blocks.append(
        Bbox.from_extents(ax.bbox.x0, baseline - 2 * scale, ax.bbox.x1, baseline + 2 * scale)
    )
    limits = ax.bbox.padded(-4 * scale)
    anchors = {}
    for g, coords in points.items():
        anchors[g] = coords[np.argmin(np.linalg.norm(coords - coords.mean(axis=0), axis=1))]
    for g in sorted(groups, key=lambda g: -len(NAMES[g])):
        x, y = anchors[g]
        label = ax.text(0, 0, NAMES[g], fontsize=9, ha="center", va="center", zorder=5)
        box = label.get_window_extent(renderer)
        w, h = box.width + 6 * scale, box.height + 4 * scale
        options = []
        for dy in np.arange(-140, 141, 7) * scale:
            for dx in np.arange(-170, 171, 10) * scale:
                b = Bbox.from_bounds(x + dx - w / 2, y + dy - h / 2, w, h)
                if (
                    not limits.contains(b.x0, b.y0)
                    or not limits.contains(b.x1, b.y1)
                    or b.count_overlaps(blocks)
                ):
                    continue
                distance = math.hypot(max(0, abs(dx) - w / 2), max(0, abs(dy) - h / 2))
                options.append((distance + 0.1 * math.hypot(dx, dy), dx, dy, b))
        if not options:
            raise ValueError(f"no space for {g}")
        _, dx, dy, box = min(options, key=lambda o: o[0])
        blocks.append(box)
        loc = ax.transData.inverted().transform((x + dx, y + dy))
        label.set_position(loc)
        edge = ax.transData.inverted().transform(
            (np.clip(x, box.x0, box.x1), np.clip(y, box.y0, box.y1))
        )
        ax.annotate(
            "",
            xy=ax.transData.inverted().transform((x, y)),
            xytext=edge,
            arrowprops=dict(arrowstyle="-", lw=0.65, color="#778391", shrinkA=0, shrinkB=4),
        )


def scatter(df: pd.DataFrame, folder: Path, means: bool = False) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.18, wspace=0.18)
    for ax, (budget, part) in zip(axes, df.groupby("budget"), strict=True):
        ax.set_title(f"{SHORT[budget]} training windows", loc="left", weight="bold")
        ax.axhline(1, ls=(0, (5, 4)), color="#6f7881", lw=1, zorder=1)
        if part[AREA].min() > 0:
            ax.set_xscale("log")
        groups = {}
        spans = []
        if means:
            for g, d in part.groupby("generator"):
                x, y = d[AREA], d[CRPS]
                ax.errorbar(
                    x.mean(),
                    y.mean(),
                    xerr=x.std(),
                    yerr=y.std(),
                    fmt="o",
                    ms=5.5,
                    color=PALETTE[0],
                    ecolor="#688da7",
                    capsize=3,
                    elinewidth=1.35,
                )
                groups[g] = [(x.mean(), y.mean())]
                spans.append(
                    [
                        (x.mean() - x.std(), y.mean() - y.std()),
                        (x.mean() + x.std(), y.mean() + y.std()),
                    ]
                )
        else:
            for (s, d), color, marker, size in zip(
                part.groupby("init_seed"), PALETTE[:3], ("o", "P", "s"), (80, 57, 19), strict=True
            ):
                ax.scatter(
                    d[AREA],
                    d[CRPS],
                    s=size,
                    marker=marker,
                    facecolors="none" if s == 0 else color,
                    edgecolors=color if s == 0 else "white",
                    linewidths=1.35 if s == 0 else 0.45,
                    label=f"Seed {s}",
                    alpha=0.97,
                    zorder=3,
                )
            groups = {g: d[[AREA, CRPS]].values for g, d in part.groupby("generator")}
            for coords in groups.values():
                spans.append([coords.min(axis=0), coords.max(axis=0)])
                ordered = coords[np.argsort(coords[:, 1])]
                ax.plot(*ordered.T, color="#a6b1bd", alpha=0.85, linewidth=0.9, zorder=2)
            if sum(len(artist.get_offsets()) for artist in ax.collections) != len(part):
                raise ValueError("scatter point count mismatch")
        from matplotlib.ticker import FixedLocator, StrMethodFormatter

        ticks = (
            [10, 15, 20, 30, 50, 75, 100, 150]
            if budget == BUDGETS[0]
            else [30, 50, 100, 200, 400, 800, 1500, 2500]
        )
        if part[AREA].min() > 0:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Prequential model length (million nats, log scale)")
        ax.margins(x=0.16, y=0.14)
        ax.grid(axis="y", lw=0.45, alpha=0.25)
        x = part[AREA]
        ax.set_xlim(x.min() / 1.75, x.max() * 1.85)
        annotate(ax, groups, spans)
    axes[0].set_ylabel("CRPS / seasonal naive")
    if means:
        fig.text(
            0.5, 0.038, "Mean ± one sample standard deviation across initializations", ha="center"
        )
    else:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    save(fig, folder, "means" if means else "prequential_vs_crps")


def figures(data: dict, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9ea6ad",
            "text.color": "#182c3d",
            "axes.labelcolor": "#182c3d",
            "axes.titlepad": 10,
        }
    )
    scatter(data["measurements"], folder)
    scatter(data["measurements"], folder, True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for ax, (budget, d) in zip(axes, data["variation"].groupby("budget"), strict=True):
        for i, k in enumerate([AREA, REQ]):
            part = d[d.metric == k].sort_values("generator")
            y = np.arange(len(part))
            ax.barh(
                y + 0.17 * (2 * i - 1),
                100 * part.cv,
                height=0.31,
                color=PALETTE[i],
                label=["Prequential", "Requential"][i],
            )
            ax.set_yticks(y, part.generator.map(NAMES))
        ax.set_title(SHORT[budget], loc="left", weight="bold")
        ax.set_xlabel("Coefficient of variation (%)")
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="best")
    save(fig, folder, "variability")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), layout="constrained")
    for j, (budget, d) in enumerate(data["agreement"].groupby("budget")):
        for i, method in enumerate(["spearman", "kendall"]):
            ax = axes[i, j]
            for z, k in enumerate([AREA, REQ]):
                part = d[d.metric == k]
                ax.plot(
                    part.pair,
                    part[method],
                    marker=["o", "^"][z],
                    color=PALETTE[z],
                    lw=1.25,
                    ls=["-", "--"][z],
                    label=["Prequential", "Requential"][z],
                )
            ax.set_ylim(min(0.75, d[d.metric.isin([AREA, REQ])][method].min() - 0.04), 1.025)
            ax.grid(axis="y", alpha=0.23)
            ax.set_ylabel(method.title())
            if i == 0:
                ax.set_title(SHORT[budget], loc="left", weight="bold")
            else:
                ax.set_xlabel("Initialization pair")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False
    )
    save(fig, folder, "ranking")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, (budget, d) in zip(axes, data["correlations"].groupby("budget"), strict=True):
        for idx, seed in enumerate([*map(str, SEEDS), "mean"]):
            part = d[(d.metric == AREA) & (d.seed == seed)]
            x = np.arange(len(part)) + 0.17 * (idx - 1.5)
            ax.vlines(x, part.low, part.high, color=PALETTE[idx], lw=1.55)
            ax.scatter(
                x,
                part.estimate,
                color=PALETTE[idx],
                s=40,
                label=f"Seed {seed}" if seed != "mean" else "Generator means",
            )
        ax.set_xticks(np.arange(len(CORRELATIONS)), CORRELATIONS)
        ax.axhline(0, lw=0.9, ls="--", color="#78818a")
        ax.set_title(SHORT[budget], loc="left", weight="bold")
        ax.set_ylim(-1.06, 1.06)
        ax.grid(axis="y", alpha=0.19)
    axes[0].set_ylabel("Correlation with CRPS ratio (95% bootstrap interval)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False
    )
    save(fig, folder, "correlations")


def report(root: Path, data: dict) -> None:
    from datetime import UTC, datetime

    events = [
        line
        for name in ("supervisor", "parallel", "finish")
        if (log := root / "logs" / f"{name}.log").exists()
        for line in log.read_text().splitlines()
    ]
    start = min(float(e.split()[0]) for e in events if " started " in e)
    end = max(float(e.split()[0]) for e in events if " finished " in e)
    df = data["measurements"]
    text = [
        "# Prequential coding and initialization sensitivity",
        "",
        f"The paired grid contains {len(df)} direct fits, {len(df)} downstream evaluations, and {len(df) * 55:,} task scores.",
        f"Production ran from {datetime.fromtimestamp(start, UTC).isoformat()} to {datetime.fromtimestamp(end, UTC).isoformat()} across GPU workers.",
        f"The elapsed time of {(end - start) / 3600:.2f} hours includes training and forecasting.",
        "See the [audit] for protocol checks, failure recovery, tests, and exact replay differences.",
        "",
        *(
            (root / "findings.md").read_text().splitlines()
            if (root / "findings.md").exists()
            else []
        ),
        "",
        "## Paired generator comparisons",
        "",
        "A positive correlation with CRPS means that larger estimates accompany worse relative forecasts.",
        "I rank longer codes first and lower CRPS first, assigning average ranks to ties.",
        "Sample SD uses two degrees of freedom, and CV and relative range use the absolute sample mean as denominator.",
        "In the primary figure, faint segments connect the three points for each family.",
        "The CSV tables use original units for each estimator.",
        "The primary correlations use 11 families.",
        "The mean analysis first averages both outcomes within each family.",
        "Percentile intervals use 10,000 paired family resamples with NumPy seed 42, shared indices across comparisons, and ranks recomputed with average ties.",
        "The intervals describe sensitivity to the sampled families conditional on the three initializations.",
        "They exclude uncertainty over new data streams, tasks, architectures, and training protocols.",
        "Leave-one-out ranges omit one whole family at a time.",
        "The ratio of within-family to between-family variation divides the root mean sample variance across seeds by the sample SD of family means.",
    ]
    for b in BUDGETS:

        def subset(name, metric, b=b):
            table = data[name]
            return table[(table.budget == b) & (table.metric == metric)]

        text.extend(
            [
                "",
                f"### {SHORT[b]} windows",
                "",
                "| Generator | EMA million nats, mean ± SD | CV | CRPS ratio, mean ± SD | CV | Max rank shift |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        a, c = [subset("variation", k).set_index("generator") for k in (AREA, CRPS)]
        r = subset("ranks", AREA).set_index("generator")
        for g in a.index:
            text.append(
                f"| {NAMES[g]} | {a.at[g, 'mean']:.3f} ± {a.at[g, 'sd']:.3f} | {a.at[g, 'cv']:.2%} | {c.at[g, 'mean']:.4f} ± {c.at[g, 'sd']:.4f} | {c.at[g, 'cv']:.2%} | {r.at[g, 'max_shift']:.0f} |"
            )
        text.extend(["", "| Summary | Spearman | Kendall | Pearson |", "|---|---:|---:|---:|"])
        assoc = subset("correlations", AREA)
        for seed, part in assoc.groupby("seed", sort=False):
            label = "Family means" if seed == "mean" else f"Seed {seed}"
            text.append(
                "| "
                + label
                + " | "
                + " | ".join(
                    f"{z.estimate:.3f} [{z.low:.3f}, {z.high:.3f}]" for z in part.itertuples()
                )
                + " |"
            )
        rho = assoc[(assoc.method == "Spearman") & (assoc.seed != "mean")]
        avg = assoc[(assoc.method == "Spearman") & (assoc.seed == "mean")].iloc[0]
        text.extend(
            [
                "",
                f"The seed-wise Spearman estimates span {rho.estimate.min():.3f} to {rho.estimate.max():.3f}.",
                f"The leave-one-family-out Spearman range for means is {avg.loo_min:.3f} to {avg.loo_max:.3f}.",
                f"Omitting {NAMES[avg.influential]} changes this estimate most.",
                f"The highest relative variation in EMA area occurs for {NAMES[a.cv.idxmax()]} ({a.cv.max():.2%}) and in CRPS for {NAMES[c.cv.idxmax()]} ({c.cv.max():.2%}).",
                "",
                "| Metric | Median CV | Within / between SD | Pairwise Spearman | Pairwise Kendall |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for metric, label in [
            (AREA, "EMA area"),
            (RAW, "Raw area"),
            (REQ, "Requential KL"),
            (CRPS, "CRPS ratio"),
        ]:
            p = subset("agreement", metric)
            text.append(
                f"| {label} | {subset('variation', metric).cv.median():.2%} | {subset('dispersion', metric).ratio.iloc[0]:.3f} | {p.spearman.min():.3f} to {p.spearman.max():.3f} | {p.kendall.min():.3f} to {p.kendall.max():.3f} |"
            )
    text.extend(
        [
            "",
            *(
                (root / "interpretation.md").read_text().splitlines()
                if (root / "interpretation.md").exists()
                else []
            ),
            "",
            "## Scope of inference",
            "",
            "Three paired seeds can reveal rank reversals and large sensitivity to initialization.",
            "They provide only two degrees of freedom for each within-generator SD.",
            "Under independent normal seed effects, a 95% interval for the population SD spans 0.52 to 6.28 times the sample SD with three seeds and 0.60 to 2.87 with five.",
            "I recommend five seeds if the goal is to estimate variability or distinguish close ranks, especially for unstable families.",
            "They would leave the family count at eleven.",
            "A broader claim about generator selection needs additional independently chosen families.",
            "Only seeds zero through two enter this experiment.",
            "",
            "## Files",
            "",
            "The [manifest] maps each experiment ID to its protocol.",
            "The [measurements] table links to the corresponding raw and EMA checkpoint by path and SHA-256.",
            "The [task scores], [variation], [ranks], [agreement], [dispersion], [correlations], and [leave-one-out] tables contain the full results.",
            "The [figures] directory contains PNG and PDF exports.",
            "See [reproduction] for commands.",
            "",
            "[audit]: audit.md",
            "[manifest]: manifest.json",
            "[measurements]: measurements.csv",
            "[task scores]: per-task.csv",
            "[variation]: variation.csv",
            "[ranks]: ranks.csv",
            "[agreement]: agreement.csv",
            "[dispersion]: dispersion.csv",
            "[correlations]: correlations.csv",
            "[leave-one-out]: leave-one-out.csv",
            "[figures]: figures/",
            "[reproduction]: reproduction.md",
        ]
    )
    (root / "report.md").write_text("\n".join(text) + "\n")


def main(root: Path) -> None:
    data = statistics(paired(root))
    for name, frame in data.items():
        frame.to_csv(root / f"{name}.csv", index=False)
    figures(data, root / "figures")
    report(root, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Production directory or folder of figure CSVs")
    parser.add_argument("--plot-to", type=Path, help="Render the four CSVs into a new directory")
    args = parser.parse_args()
    if args.plot_to is None:
        main(args.root)
    else:
        tables = {
            name: pd.read_csv(args.root / f"{name}.csv", float_precision="round_trip")
            for name in ("measurements", "variation", "agreement", "correlations")
        }
        args.plot_to.mkdir(parents=True, exist_ok=False)
        figures(tables, args.plot_to)
