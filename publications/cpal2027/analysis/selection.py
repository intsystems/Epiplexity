"""Reproduce fixed-budget selection, target similarity, and lag checks on archived data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
from scipy.special import betainc
from scipy.stats import rankdata, spearmanr

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "data"
ARCHIVE = DATA / "archive"
NAME = {
    "pre": "Prequential area",
    "req": "Requential KL",
    "vi": r"Predictive $\mathcal V$-information",
    "knn": "5-NN distance",
    "mmd": "Gaussian MMD",
    "energy": "Energy distance",
    "w1": "Wasserstein-1",
    "sw1": "Sliced Wasserstein-1",
    "lofo": "Cross-family validation",
    "oracle": "Best per task (oracle)",
}
SOURCE = ("pre", "req", "vi")
DIST = ("knn", "mmd", "energy", "w1", "sw1")
NBUDGET = {1: 1999872, 2: 39999488}
LABEL = {1: "2M", 2: "40M"}


def read(name):
    return pd.read_csv(ARCHIVE / f"{name}.csv")


def rho(x, y):
    return float(spearmanr(x, y).statistic)


def geo(x):
    return float(np.exp(np.log(x).mean()))


def correlation_interval(x, y):
    """Paired bootstrap across the eleven generators, conditional on fitted runs."""
    rng = np.random.default_rng(11830)
    idx = rng.integers(0, len(x), size=(10000, len(x)))
    u, v = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)
    u -= u.mean(axis=1)[:, None]
    v -= v.mean(axis=1)[:, None]
    denominator = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    valid = denominator > 0
    return np.quantile((u * v).sum(axis=1)[valid] / denominator[valid], [0.025, 0.975])


def archived_shape():
    runs = read("run_statistics")
    primary = runs.query("init_seed == 0")
    scores = read("task_ratios").merge(
        primary[["series", "generator", "run"]],
        on=["series", "generator", "run"], validate="many_to_one",
    )
    families = read("task_families").set_index("config")["family"].sort_index()
    generators = sorted(primary.generator.unique())
    assert (len(runs), len(primary), len(scores)) == (23, 22, 2 * 55 * 11)
    assert len(families) == 55 and families.nunique() == 19 and len(generators) == 11
    assert set(scores.config) == set(families.index)
    assert all((primary[primary.series == s].n_windows == n).all() for s, n in NBUDGET.items())
    exp = read("distances").query("block == 0")
    assert (len(exp), exp.config.nunique(), exp.generator.nunique()) == (55 * 11, 55, 11)
    distances = {
        k: exp.pivot(index="config", columns="generator", values=k).loc[families.index, generators]
        for k in DIST
    }
    return primary, scores, families, generators, distances


def derive():
    primary, scores, families, generators, distances = archived_shape()
    counts = []
    corrs = []
    detail = []
    family_bootstrap = read("family_bootstrap")
    for s in NBUDGET:
        rows = primary.query("series == @s").set_index("generator").loc[generators]
        z = scores.query("series == @s")
        crps = z.pivot(index="config", columns="generator", values="crps_ratio").loc[
            families.index, generators
        ].to_numpy()
        nll = z.pivot(index="config", columns="generator", values="nll_nats_per_point").loc[
            families.index, generators
        ].to_numpy()
        assert crps.shape == (55, 11) and np.all(crps > 0) and np.isfinite(nll).all()
        aggregate = np.exp(np.log(crps).mean(axis=0))
        np.testing.assert_allclose(aggregate, rows.crps_geo.to_numpy(), rtol=1e-11)
        np.testing.assert_allclose(nll.mean(axis=0), rows.nll_mean_nats_per_point.to_numpy(), rtol=1e-11)
        avail = {"pre": rows["area_ema_mbits"].to_numpy()}
        for tag, table, value in [
            ("req", "requential_vs_crps_2m", "estimated_kl_bits"),
            ("vi", "v_information_vs_crps", "v_information_bits_per_window"),
        ]:
            yz = read(table).query("series == @s and init_seed == 0")
            if not len(yz):
                assert (tag, s) == ("req", 2)
                continue
            yz = yz.set_index("generator").loc[generators]
            np.testing.assert_array_equal(yz["run"], rows["run"])
            np.testing.assert_array_equal(yz["n_windows"], rows["n_windows"])
            np.testing.assert_allclose(yz.crps_geo, aggregate)
            avail[tag] = yz[value].to_numpy()

        preference = {}
        for tag, values in avail.items():
            preference[tag] = np.broadcast_to(values, crps.shape)
            a = rho(values, -aggregate)
            lo, hi = correlation_interval(values, -aggregate)
            nll_corr = rho(values, -nll.mean(axis=0))
            within = np.array([rho(values, -r) for r in crps])
            counts.append({
                "budget": s, "method": tag, "matched_rho": within.mean(),
                "off_family": np.nan, "gap_low": np.nan, "gap_high": np.nan,
            })
            corrs.append({
                "budget": s, "method": tag, "aggregate_crps_rho": a,
                "lo95": lo, "hi95": hi, "aggregate_nll_rho": nll_corr,
                "mean_within_task_crps_rho": within.mean(),
            })
        for tag, dist in distances.items():
            preference[tag] = -dist.to_numpy()
            matched = np.array([rho(d, c) for d, c in zip(dist.to_numpy(), crps)])
            # Keep the target scores fixed and change only the histories supplying the distances.
            r = rankdata(dist.to_numpy(), axis=1) - 6
            g = rankdata(crps, axis=1) - 6
            all_corrs = g @ r.T / np.outer(np.linalg.norm(g, axis=1), np.linalg.norm(r, axis=1))
            not_family = families.to_numpy()[:, None] != families.to_numpy()[None, :]
            off_family = (all_corrs * not_family).sum(axis=1) / not_family.sum(axis=1)
            b = family_bootstrap.query(
                "series == @s and measure == @tag and contrast == 'own_minus_other'"
            ).iloc[0]
            np.testing.assert_allclose(matched.mean() - off_family.mean(), b.estimate, rtol=1e-10)
            counts.append({
                "budget": s, "method": tag, "matched_rho": matched.mean(),
                "off_family": off_family.mean(), "gap_low": b.lo95, "gap_high": b.hi95,
            })
        held_families = families.to_numpy()
        preference["lofo"] = np.array([
            -np.log(crps[held_families != f]).mean(axis=0) for f in held_families
        ])
        preference["oracle"] = -crps  # Upper bound for the shortlist diagnostic only.
        winners = crps.argmin(axis=1)
        sorted_generators = np.array(generators)
        for method, p in preference.items():
            first = np.argsort(-p, kind="stable", axis=1)
            picked = first[:, 0]
            winner_at_three = (first[:, :3] == winners[:, None]).any(axis=1)
            result = crps[np.arange(len(crps)), picked]
            detail.append({
                "budget": s,
                "method": method,
                "geo_crps": geo(result),
                "regret_ratio": geo(result / crps.min(axis=1)),
                "winner_at_one": int((picked == winners).sum()),
                "winner_at_three": int(winner_at_three.sum()),
                "chosen_generators": ",".join(np.unique(sorted_generators[picked])),
            })
        baseline = detail[-2]
        assert baseline["method"] == "lofo" and baseline["chosen_generators"] == "kernelsynth"
    source = pd.DataFrame(corrs)
    similarity = pd.DataFrame(counts)
    selection = pd.DataFrame(detail)
    for name, df in (("source", source), ("similarity", similarity), ("choice", selection)):
        df.to_csv(DATA / f"{name}-summary.csv", index=False)
    return source, similarity, selection


def fnum(x):
    return f"{0 if abs(x) < 0.005 else x:.2f}"


def table_rows(source, similarity, choice):
    def tex(filename, rows):
        (DATA / f"{filename}.tex").write_text(
            "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n",
            encoding="utf-8",
        )

    tex("source-rows", [
        [
            NAME[r.method], LABEL[r.budget], f"${fnum(r.aggregate_crps_rho)}$",
            f"$[{fnum(r.lo95)},\\,{fnum(r.hi95)}]$",
            f"${r.mean_within_task_crps_rho:.3f}$",
        ]
        for r in source.itertuples()
    ])
    tex("similarity-rows", [
        [
            NAME[r.method], LABEL[r.budget], f"{r.matched_rho:.3f}",
            f"{r.off_family:.3f}", f"{r.matched_rho-r.off_family:.3f}",
            f"$[{r.gap_low:.3f},\\,{r.gap_high:.3f}]$",
        ]
        for r in similarity[similarity.method.isin(DIST)].itertuples()
    ])
    checked = ("pre", "req", "vi", "knn", "mmd", "lofo", "oracle")
    e = choice.set_index(["method", "budget"])
    tex("choice-rows", [
        [NAME[t], *[
            value
            for s in NBUDGET
            for value in (
                (
                    f"{e.loc[(t, s), 'geo_crps']:.3f}",
                    int(e.loc[(t, s), 'winner_at_one']),
                    int(e.loc[(t, s), 'winner_at_three']),
                )
                if (t, s) in e.index else ("--", "--", "--")
            )
        ]]
        for t in checked
    ])


def lag_rows():
    paths = read("paired_paths")
    assert len(paths) == 80 and int(paths.prefixes.sum()) == 10_485_760
    assert (paths[["max_loss_gap", "max_population_area_gap", "max_heldout_area_gap"]] == 0).all().all()
    assert (paths.control_max_population_area_gap > 0).all()
    pilot = read("pilot")
    a = float(pilot["a"].iloc[0])
    m = pilot["pairs"].to_numpy()
    p = np.full(len(m), 0.5, dtype=float)
    p[m > 0] = betainc(m[m > 0] / 2, m[m > 0] / 2, (1 - a) / 2)
    delta = 2 / np.sqrt(np.pi) * (np.sqrt(1 + a*a) - np.sqrt(1 - a*a))
    n = pilot.trials.to_numpy()
    np.testing.assert_allclose(p, pilot.error_theory, rtol=1e-10)
    np.testing.assert_allclose(delta * p, pilot.excess_theory, rtol=1e-10)
    np.testing.assert_allclose(pilot.wrong / n, pilot.error_mc, rtol=1e-10)
    assert ((p >= pilot.bonferroni_lo) & (p <= pilot.bonferroni_hi)).all()
    rows = [
        f"{r.pairs} & {r.error_theory:.5f} & {r.error_mc:.5f} & "
        f"{r.excess_theory:.5f} & "
        f"${r.excess_mc:.5f}\\,\\pm\\,{r.excess_se:.5f}$ " + r"\\"
        for r in pilot[pilot.pairs.isin([0, 4, 8, 16, 32])].itertuples()
    ]
    (DATA / "lag-rows.tex").write_text("\n".join(rows) + "\n")


def draw(similarity, choice):
    family = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 7.7, "axes.labelsize": 7.3,
        "axes.titlesize": 8.2, "axes.edgecolor": "#35404a", "axes.linewidth": .65,
        "xtick.labelsize": 7.1, "pdf.fonttype": 42, "text.color": "#162535",
        "xtick.color": "#162535", "ytick.color": "#162535",
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.57), gridspec_kw={"width_ratios": [1.055, .945]})
    fig.subplots_adjust(left=.27, right=.99, bottom=.32, top=.88, wspace=.23)
    ax, bx = axes
    keys = [*SOURCE, "knn", "mmd", "lofo"]
    y = {key: j for j, key in enumerate(keys)}
    labels = [NAME[k].replace(r"$\mathcal V$", "V") for k in keys]
    colors = {1: "#42647e", 2: "#b2572a"}
    markers = {1: "o", 2: "s"}
    offset = {1: -.14, 2: .14}
    ax.set_xlim(-.15, .54)
    ax.set_xticks([-.1, 0, .2, .4])
    ax.axvline(0, color="#7f8b98", lw=.8, zorder=0)
    bx.set_xscale("log")
    bx.set_xlim(.58, 1.40)
    bx.xaxis.set_major_locator(FixedLocator([.65, .80, 1., 1.25]))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    bx.minorticks_off()
    bx.axvline(1, color="#7f8b98", lw=.8, zorder=0)
    for row in choice[choice.method.eq("oracle")].itertuples():
        bx.axvline(
            row.geo_crps, color=colors[row.budget], lw=.85,
            ls=(0, (3, 2)), alpha=.84, zorder=1,
        )
    for z in axes:
        z.set_ylim(5.52, -.53)
        z.set_yticks(list(y.values()))
        z.tick_params(axis="y", length=0, pad=5)
        z.tick_params(axis="x", direction="out", length=2.3, pad=3)
        z.grid(axis="x", color="#e8edf2", lw=.6)
        z.axhline(2.5, color="#d7dee4", lw=.6, zorder=0)
        z.spines[["top", "right", "left"]].set_visible(False)
        z.set_axisbelow(True)
    # Label the benchmark references in the panel as well as in the caption.
    bx.text(.615, -.30, "Oracle", ha="center", va="center", fontsize=6.1, zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": .45})
    bx.text(1., -.30, "Naïve", ha="center", va="center", fontsize=6.1, zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": .45})
    ax.set_yticklabels(labels)
    bx.set_yticklabels([])
    for row in similarity[similarity.method.isin(keys)].itertuples():
        c, mark = colors[row.budget], markers[row.budget]
        yy = y[row.method] + offset[row.budget]
        if np.isfinite(row.off_family):
            ax.plot([row.off_family, row.matched_rho], [yy, yy],
                    color=c, alpha=.58, lw=1.1)
            ax.plot(row.off_family, yy, marker=mark, markersize=4.2, markerfacecolor="white",
                    markeredgecolor=c, markeredgewidth=.9)
        ax.plot(row.matched_rho, yy, marker=mark, markersize=4.2, color=c)
    for row in choice[choice.method.isin(keys)].itertuples():
        bx.plot(row.geo_crps, y[row.method] + offset[row.budget], marker=markers[row.budget],
                markersize=4.2, color=colors[row.budget])
    ax.set_title("(a) Association with better CRPS", loc="left", fontweight="bold", pad=6)
    bx.set_title("(b) Forecast error by selection rule", loc="left", fontweight="bold", pad=6)
    ax.set_xlabel("Mean Spearman correlation")
    bx.set_xlabel("Geometric mean relative CRPS")
    handles = [
        Line2D([], [], marker=markers[s], ls="none", color=colors[s], markersize=4.2,
               label=f"{LABEL[s]} windows")
        for s in NBUDGET
    ]
    handles.extend(
        Line2D([], [], marker=markers[s], ls="none", markeredgecolor=colors[s],
               markerfacecolor="white", markersize=4.2,
               label=f"{LABEL[s]} mismatched histories")
        for s in NBUDGET
    )
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False,
               borderaxespad=.30, columnspacing=1.55)
    fig.savefig(PAPER / "figures" / "selection.pdf", metadata={"Title": "Generator selection",
                                                              "Author": "",
                                                              "CreationDate": None,
                                                              "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    a, b, c = derive()
    table_rows(a, b, c)
    lag_rows()
    draw(b, c)
    print(a.to_string(index=False))
    print(c[c.method.isin([*SOURCE, "knn", "mmd", "lofo", "oracle"])].to_string(index=False))
    print("Verified the controlled lag experiment's 80 coupled paths and 33 theoretical pilot points.")
