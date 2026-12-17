"""Numerical cross-checks of the distance estimators and summary tables."""

import numpy as np
import pandas as pd
from analyse import NAMES, D
from distances import describe, directions, measures, rank_features
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import energy_distance, wasserstein_distance


def check_math():
    x = np.array([0, 1, 2, 5, 7, 8], dtype=float)
    y = np.array([0, 2, 3, 4, 6, 8, 10], dtype=float)
    u = directions(1)
    a, b = [describe(t[:, None], 1, u, u) for t in (x, y)]
    actual = measures(a, b, 1)
    np.testing.assert_allclose(actual[1:3], wasserstein_distance(x, y), atol=1e-12)
    np.testing.assert_allclose(actual[3], energy_distance(x, y), atol=1e-12)
    np.testing.assert_allclose(actual[1:], measures(b, a, 1)[1:], atol=1e-12)
    np.testing.assert_allclose(measures(a, a, 1)[1:], 0, atol=1e-8)
    # Check RBF MMD against the pooled Gram matrix with signed masses.
    v = np.r_[x, y][:, None]
    w = np.r_[np.ones(len(x)) / len(x), -np.ones(len(y)) / len(y)]
    np.testing.assert_allclose(actual[4] ** 2, w @ np.exp(-(cdist(v, v) ** 2) / 2) @ w)
    np.testing.assert_allclose(
        actual[0], cKDTree(y[:, None]).query(x[:, None], k=5)[0][:, -1].mean()
    )
    np.testing.assert_allclose(
        rank_features(np.array([[1], [1], [3], [9]]), np.array([True, True, True, False])).ravel(),
        [1 / 3, 1 / 3, 5 / 6, 1],
    )
    # Equal point masses in two dimensions admit a direct assignment solution.
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(31)
    features, transformed = rng.normal(size=(2, 15, 2))
    directions_a = directions(2)
    result = measures(
        describe(features, 1, directions_a, directions_a),
        describe(transformed, 1, directions_a, directions_a),
        1,
    )
    cost = cdist(features, transformed)
    np.testing.assert_allclose(result[1], cost[linear_sum_assignment(cost)].mean())
    np.testing.assert_allclose(
        result[2],
        np.mean([wasserstein_distance(features @ v, transformed @ v) for v in directions_a.T]),
    )


def check_tables():
    for prefix in ("", "percentile_"):
        d = pd.read_csv(D / (prefix + "distances.csv"))
        assert len(d) == 1210 and not d.duplicated(["block", "generator", "config"]).any()
        assert np.isfinite(d[list(NAMES)]).all().all()
        assert (d.sw1 <= d.w1 + 1e-10).all()
        table = pd.read_csv(D / (prefix + "summary.csv"))
        assert np.isfinite(table.select_dtypes("number")).all().all()
    ref = (
        pd.read_csv(D / "summary.csv")
        .query("subset=='all' and block==0 and score=='crps' and measure=='knn'")
        .sort_values("series")
    )
    np.testing.assert_allclose(ref.global_rho, [52 / 110, 49 / 110])
    np.testing.assert_allclose(ref.median_rho, [60 / 110, 58 / 110])
    np.testing.assert_array_equal(ref.positive, [48, 52])
    print("Verified distance estimators, both reference frames and original 5-NN summaries.")


def check_manuscript():
    """Check the two main-text rows and paired intervals against the analysis."""
    manuscript = D.parents[1] / "main.tex"
    if not manuscript.exists():
        return
    text = " ".join(manuscript.read_text(encoding="utf-8").split())
    results = (
        pd.read_csv(D / "summary.csv")
        .query("subset=='all' and block==0 and score=='crps'")
        .set_index(["measure", "series"])
    )
    intervals = (
        pd.read_csv(D / "family_bootstrap.csv")
        .query("series==2 and contrast=='own_minus_other'")
        .set_index("measure")
    )
    for key, label in [("knn", "5-NN"), ("mmd", "Gaussian MMD")]:
        rows = results.loc[key].sort_index()
        vals = rows[["mean_rho", "other_mean"]].values.ravel()
        assert label + " & " + " & ".join(f"{x:.3f}" for x in vals) in text
        band = intervals.loc[key]
        assert f"[{band.lo95:.3f},{band.hi95:.3f}]" in text
        assert f"{band.estimate:.3f}" in text
    print("Verified the article's matched and control correlations and paired intervals.")


if __name__ == "__main__":
    check_math()
    check_tables()
    check_manuscript()
