"""Numerical checks of identities and sharp bounds. No neural model is fitted."""

from itertools import permutations, product

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import betainc
from scipy.stats import binom, t


def check_area(rng):
    for _ in range(64):
        losses = rng.uniform(0, 3, 10)
        costs = np.r_[0, rng.uniform(0.03, 12, 9)]
        i, j = np.triu_indices(10, k=1)
        knots = (costs[i] - costs[j]) / (losses[j] - losses[i])

        def model(n, costs=costs, losses=losses):
            return np.argmin(costs + n * losses)

        for m, n in [(0, 1), (0, 15), (3, 21), (15, 52)]:
            breaks = np.unique(np.r_[m, knots[(knots > m) & (knots < n)], n])
            curve = np.array([losses[model(x)] for x in (breaks[:-1] + breaks[1:]) / 2])
            area = (curve - losses[model(n)]) @ np.diff(breaks)
            assert_allclose(
                area + m * (losses[model(m)] - losses[model(n)]),
                costs[model(n)] - costs[model(m)],
                atol=1e-10,
            )
            if m == 0:
                discrete = sum(losses[model(t)] - losses[model(n)] for t in range(n))
                assert -1e-10 <= discrete - area <= losses[model(0)] - losses[model(n)] + 1e-10


def check_range():
    training = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.65])
    evaluation = np.array([0.01, 0.04, 0.06, 0.12, 0.19, 0.78])
    times = np.arange(0, 26)[:, None]
    curves = []
    gains = []
    for p in permutations(training):
        p = np.asarray(p)
        selected = times * p > 1
        curves.append((~selected) @ p)
        gains.append((selected[9] & ~selected[2]) @ evaluation)
    assert_allclose(curves, np.broadcast_to(curves[0], np.shape(curves)), atol=1e-12)
    k = int(((training * 9 > 1) & (training * 2 <= 1)).sum())
    assert_allclose([min(gains), max(gains)], [evaluation[:k].sum(), evaluation[-k:].sum()])


def check_transfer(rng):
    subsets = np.array(list(product([0, 1], repeat=7)), bool)
    for _ in range(128):
        cost = rng.uniform(0.25, 4, 7)
        total = subsets @ cost
        p = rng.uniform(0.01, 1, 7)
        ordered = np.empty_like(p)
        ordered[np.argsort(p)] = np.sort(rng.uniform(0.03, 0.9, 7))
        for q in (ordered, rng.uniform(0.01, 1, 7)):
            delta = max(abs(p - q))
            value = subsets @ (q * cost)
            for n in [1, 2, 4, 8, 16]:
                j = np.argmin(total - n * (subsets @ (p * cost)))
                assert np.array_equal(subsets[j], p * n > 1)
                ok = total <= total[j]
                replacement = (subsets[ok] & ~subsets[j]) @ cost
                assert (value[ok] - value[j] <= 2 * delta * replacement + 1e-11).all()
                if q is ordered:
                    assert_allclose(value[ok].max(), value[j])
    for eps in [1e-3, 1e-6, 1e-9]:
        delta = 0.1
        p = np.array([0.25 + eps, 0.25])
        q = p + np.array([-delta, delta])
        assert (p * 4 > 1).tolist() == [True, False]
        assert_allclose(q[1] - q[0], 2 * delta - eps)


def check_rolling():
    # The KL expectation separates into marginal binomial sums for each outcome.
    k = 8192
    probs = [np.array([0.5, 0.25, 0.25]), np.array([0.125, 0.625, 0.25])]
    risk = 0.0
    for pi, row in zip([0.25, 0.75], probs, strict=True):
        m = np.arange(k + 1)
        # E[log q] = E[log(B+1)] - E[log(M+b)].
        log_den = binom.pmf(m, k, pi) @ np.log(m + len(row))
        for p in row:
            log_count = binom.pmf(m, k, pi * p) @ np.log(m + 1)
            risk += pi * p * (np.log(p) + log_den - log_count)
    assert_allclose(k * risk, len(probs) * (len(probs[0]) - 1) / 2, rtol=0.005)


def check_lags(rng):
    for lag in (1, 5, 17):
        x = rng.normal(size=512)
        y = x * (-1.0) ** (np.arange(len(x)) // lag)

        def losses(x, lag=lag):
            a, b = x[:-lag], x[lag:]
            coef = np.r_[0, np.cumsum(a * b) / (1 + np.cumsum(a * a))]
            return (b - coef[:-1] * a) ** 2

        assert_allclose(losses(x), losses(y))
        for m in range(1, lag + 1):
            a = np.array([0.06, 0.22, 0.52, 0.78])
            assert_allclose(
                betainc(m / 2, m / 2, (1 - a) / 2),
                t.cdf(-a * np.sqrt(m / (1 - a * a)), m),
            )


if __name__ == "__main__":
    rng = np.random.default_rng(2027)
    check_area(rng)
    check_range()
    check_transfer(rng)
    check_rolling()
    check_lags(rng)
    print(
        "Numerical checks passed for the area identity, permutation bounds, transfer inequality, finite conditional law and lagged observations."
    )
