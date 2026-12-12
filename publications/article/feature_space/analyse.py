"""Compare all measures against archived transfer scores, with fixed seed zero."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
D = HERE / "data"
NAMES = dict(knn="5-NN", w1="Wasserstein-1", sw1="Sliced W₁", energy="Energy", mmd="MMD")
METRICS = [*NAMES, "mmd_half", "mmd_double", "sw1_repeat"]


def family(config):
    name = config.split("/")[0]
    return re.sub("^ett[12]$", "ett", re.sub("^(m4|bitbrains|bizitobs)_.*", r"\1", name))


def aggregate(d):
    keys = ["block", "config", "generator"]
    weighted = d[METRICS].mul(d.n, axis=0)
    t = pd.concat([d[keys + ["n"]], weighted], axis=1).groupby(keys).sum()
    t[METRICS] = t[METRICS].div(t.n, axis=0)
    return t.reset_index()


def ranks(a):
    r = rankdata(a, axis=1)
    r -= r.mean(axis=1, keepdims=True)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def panel(metrics, y, configs):
    fam = np.array([family(c) for c in configs])
    mismatch = fam[:, None] != fam[None, :]
    ry = ranks(y)
    for m, x in metrics.items():
        # Row i compares the scores for task i with each task's distance ranking.
        r = ry @ ranks(x).T
        own = np.diag(r)
        other = (r * mismatch).sum(axis=1) / mismatch.sum(axis=1)
        glob = spearmanr(x.mean(axis=0), np.log(y).mean(axis=0)).statistic
        yield m, own, other, glob


def main(prefix=""):
    d = pd.read_csv(D / (prefix + "by_length.csv"))
    runs = pd.read_csv(HERE.parent / "data/run_statistics.csv").query("init_seed==0")
    scores = pd.read_csv(HERE.parent / "data/task_ratios.csv").merge(
        runs[["series", "run", "generator", "crps_geo"]],
        on=["run", "series", "generator"],
        validate="m:1",
    )
    assert len(scores) == 1210
    y = scores.groupby(["series", "run"])
    np.testing.assert_allclose(
        y.crps_geo.first(),
        np.exp(np.log(scores.crps_ratio).groupby([scores.series, scores.run]).mean()),
    )
    results = []
    detail = []
    loo = []
    full = aggregate(d)
    full.to_csv(D / (prefix + "distances.csv"), index=False)
    for subset, tab in [
        ("all", full),
        ("length512", aggregate(d[d.length == 512])),
        ("long", aggregate(d[d.length >= 128])),
        ("n30", full[full.n >= 30]),
    ]:
        for block in (0, 1):
            grid = tab[tab.block == block].set_index(["config", "generator"]).sort_index()
            configs = grid.index.unique("config")
            fam = np.array([family(c) for c in configs])
            generators = grid.index.unique("generator")
            assert len(generators) == 11
            metrics = {m: grid[m].unstack().values for m in METRICS}
            for s in (1, 2):
                for score in ["crps", "mase"]:
                    y = (
                        scores[scores.series == s]
                        .pivot(index="config", columns="generator", values=score + "_ratio")
                        .loc[configs, generators]
                        .values
                    )
                    key = (subset, block, s, score)
                    for m, r, o, glob in panel(metrics, y, configs):
                        results.append(
                            [
                                *key,
                                m,
                                len(configs),
                                r.mean(),
                                np.median(r),
                                sum(r > 1e-10),
                                glob,
                                o.mean(),
                                (r - o).mean(),
                                sum(r > o + 1e-10),
                                pd.Series(r).groupby(fam).mean().mean(),
                            ]
                        )
                        if subset == "all":
                            for c, f, a, b in zip(configs, fam, r, o, strict=True):
                                detail.append([block, s, score, m, c, f, a, b, a - b])
                    if subset == "all" and block == 0 and score == "crps":
                        for omit in generators:
                            keep = generators != omit
                            for m, r, o, glob in panel(
                                {m: metrics[m][:, keep] for m in NAMES}, y[:, keep], configs
                            ):
                                loo.append(
                                    [s, m, omit, r.mean(), np.median(r), glob, (r - o).mean()]
                                )
    out = pd.DataFrame(
        results,
        columns=[
            "subset",
            "block",
            "series",
            "score",
            "measure",
            "n",
            "mean_rho",
            "median_rho",
            "positive",
            "global_rho",
            "other_mean",
            "gap",
            "better",
            "families_mean",
        ],
    )
    within = pd.DataFrame(
        detail,
        columns=["block", "series", "score", "measure", "config", "family", "rho", "other", "gap"],
    )
    assert within.family.nunique() == 19
    within.to_csv(D / (prefix + "by_task.csv"), index=False)
    out.to_csv(D / (prefix + "summary.csv"), index=False)
    pd.DataFrame(
        loo, columns=["series", "measure", "omitted", "mean_rho", "median_rho", "global_rho", "gap"]
    ).to_csv(D / (prefix + "leave_one_out.csv"), index=False)
    # Paired cluster bootstrap: retain all configurations of a sampled family.
    # The comparison set for each off-family control remains fixed.
    paired = []
    for s in [1, 2]:
        sub = within.query('block==0 and series==@s and score=="crps"')
        table = sub.pivot(index=["family", "config"], columns="measure", values=["rho", "gap"])
        _, ids = np.unique(table.index.get_level_values(0), return_inverse=True)
        w = np.random.default_rng(420).multinomial(19, np.ones(19) / 19, size=10000)[:, ids]
        w = w / w.sum(axis=1, keepdims=True)
        for m in NAMES:
            vals = table["rho", m]
            for name, v in [
                ("own", vals),
                ("own_minus_other", table["gap", m]),
                ("own_minus_knn", vals - table["rho", "knn"]),
            ]:
                lo, hi = np.quantile(w @ v.values, [0.025, 0.975])
                paired.append([s, m, name, v.mean(), lo, hi])
    pd.DataFrame(
        paired, columns=["series", "measure", "contrast", "estimate", "lo95", "hi95"]
    ).to_csv(D / (prefix + "family_bootstrap.csv"), index=False)
    print(out.query("subset=='all' and block==0 and score=='crps'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    main("percentile_")
