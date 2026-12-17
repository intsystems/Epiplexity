"""Reproduce the temporal-identifiability experiment on CPU. No downloaded data."""

import csv
import json
from math import log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import betainc, ndtr
from scipy.stats import binomtest, rankdata, t

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 771321
PREFIXES = 2**17
TRIALS = 250_000
REPEATS = 16
GRID_TRIALS = 100_000  # per sign and (lag, a)
HOLDOUT = 4096
GRID = [(8, 0.6), (32, 0.3), (32, 0.6), (32, 0.85), (64, 0.6)]


def save_csv(filename, rows):
    with (DATA / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def probability(a, m):
    if m == 0:
        return 0.5
    p = betainc(m / 2, m / 2, (1 - a) / 2)
    # Conditioning on the sum of squared regressors yields a Student t tail.
    np.testing.assert_allclose(p, t.cdf(-a * sqrt(m / (1 - a * a)), m), rtol=1e-11, atol=0)
    return float(p)


def crps(y, mu, sigma):
    """Realized Gaussian CRPS, computed without the population risk formula."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * ndtr(z) - 1) + sqrt(2 / pi) * np.exp(-z * z / 2) - 1 / sqrt(pi))


def risk(a, coefficient):
    """Risk on the positive source for a fitted coefficient and known variance."""
    sigma = sqrt(1 - a * a)
    return (sqrt(2 * (2 * sigma**2 + (a - coefficient) ** 2)) - sigma) / sqrt(pi)


def trajectory(rng, lag, a, n):
    """Start in stationarity and simulate n consecutive lagged transitions."""
    sigma = sqrt(1 - a * a)
    blocks = np.empty((n // lag + 1, lag))
    blocks[0] = rng.normal(size=lag)
    for j in range(n // lag):
        blocks[j + 1] = a * blocks[j] + sigma * rng.normal(size=lag)
    return blocks


def ridge_path(blocks, theta, reference, prior=0.0):
    """Use online predictions and compute both endpoints at every prefix."""
    x, y = blocks[:-1].ravel(), blocks[1:].ravel()
    v = 1 - theta**2
    b = (5 * prior + np.cumsum(x * y)) / (5 + np.cumsum(x * x))
    residual = y - np.r_[prior, b[:-1]] * x
    constant = log(2 * pi * v) / 2
    loss = constant + residual**2 / (2 * v)
    population = constant + 0.5 + (theta - b) ** 2 / (2 * v)
    # The held-out pairs are independent of training. Evaluate their quadratic
    # loss from three sample moments without allocating a prefixes x holdout array.
    u, w = reference
    heldout = constant + (np.mean(w * w) - 2 * b * np.mean(u * w) + b * b * np.mean(u * u)) / (
        2 * v
    )
    pre = np.cumsum(loss)
    n = np.arange(1, len(pre) + 1)
    return b, loss, pre - n * population, pre - n * heldout


def paired_areas(blocks, a, rng):
    u = rng.normal(size=HOLDOUT)
    w = a * u + sqrt(1 - a * a) * rng.normal(size=HOLDOUT)
    twin = blocks.copy()
    twin[1::2] *= -1
    plus = ridge_path(blocks, a, (u, w))
    minus = ridge_path(twin, -a, (u, -w))
    np.testing.assert_array_equal(plus[0], -minus[0])
    for x, y in zip(plus[1:], minus[1:], strict=True):
        np.testing.assert_array_equal(x, y)
    # Negative control. Centering both penalties at +0.5 breaks equivariance.
    broken_pos = ridge_path(blocks, a, (u, w), prior=0.5)[2]
    broken_neg = ridge_path(twin, -a, (u, -w), prior=0.5)[2]
    control = float(np.max(np.abs(broken_pos - broken_neg)))
    if control == 0:
        raise AssertionError("The asymmetric control should break exact equality.")
    return {
        "prefixes": len(plus[0]),
        "last_positive_fit": float(plus[0][-1]),
        "last_negative_fit": float(minus[0][-1]),
        "final_population_area_nats": float(plus[2][-1]),
        "max_loss_gap": float(np.max(abs(plus[1] - minus[1]))),
        "max_population_area_gap": float(np.max(abs(plus[2] - minus[2]))),
        "max_heldout_area_gap": float(np.max(abs(plus[3] - minus[3]))),
        "control_max_population_area_gap": control,
    }


def summarize(lag, a, sign, m, wrong, excess):
    p = probability(a, m)
    expected = p * (risk(a, -a) - risk(a, a))
    trials = len(wrong)
    count = int(wrong.sum())
    lo, hi = binomtest(count, trials).proportion_ci(confidence_level=0.95, method="exact")
    mean = float(excess.mean())
    se = float(excess.std(ddof=1) / sqrt(trials))
    # A wide reproducibility guard, distinct from the pointwise intervals.
    if abs(count - trials * p) > 7 * sqrt(trials * p * (1 - p)) + 3:
        raise AssertionError((a, lag, m, "identification", count, trials * p))
    if count >= 30 and abs(mean - expected) > 7 * se:
        raise AssertionError((a, lag, m, "CRPS", mean, expected))
    return dict(
        lag=lag,
        a=a,
        sign=sign,
        pairs=m,
        length=lag + m,
        trials=trials,
        wrong=count,
        error_theory=p,
        error_mc=count / trials,
        error_lo=lo,
        error_hi=hi,
        excess_theory=expected,
        excess_mc=mean,
        excess_se=se,
    )


def original_run():
    """Retain the original order of random draws in the 250,000-trial pilot."""
    lag, a = 32, 0.6
    sigma = sqrt(1 - a * a)
    rng = np.random.default_rng(SEED)
    blocks = trajectory(rng, lag, a, PREFIXES)
    check = paired_areas(blocks, a, np.random.default_rng([SEED, 1]))
    signs = rng.choice([-1, 1], TRIALS)
    u = rng.normal(size=TRIALS)
    y = signs * a * u + sigma * rng.normal(size=TRIALS)
    pos, neg = crps(y, a * u, sigma), crps(y, -a * u, sigma)
    oracle = np.where(signs > 0, pos, neg)
    check.update(
        matched_crps_mc=float(oracle.mean()),
        mismatched_crps_mc=float(np.where(signs < 0, pos, neg).mean()),
        matched_crps=risk(a, a),
        mismatched_crps=risk(a, -a),
    )
    score = np.zeros(TRIALS)
    rows = []
    for m in range(lag + 1):
        if m:
            x = rng.normal(size=TRIALS)
            z = signs * a * x + sigma * rng.normal(size=TRIALS)
            score += x * z
        pred = np.sign(score) if m else rng.choice([-1, 1], TRIALS)
        excess = np.where(pred > 0, pos, neg) - oracle
        row = summarize(lag, a, "pooled", m, pred != signs, excess)
        lo, hi = binomtest(row["wrong"], TRIALS).proportion_ci(1 - 0.05 / (lag + 1), method="exact")
        row.update(bonferroni_lo=lo, bonferroni_hi=hi)
        rows.append(row)
    check["outside_pointwise"] = [
        r["pairs"] for r in rows if not r["error_lo"] <= r["error_theory"] <= r["error_hi"]
    ]
    check["outside_simultaneous"] = [
        r["pairs"]
        for r in rows
        if not r["bonferroni_lo"] <= r["error_theory"] <= r["bonferroni_hi"]
    ]
    return check, rows


def history_run(rng, lag, a, sign, fits):
    """Simulate ordered histories and classify each sign separately."""
    sigma = sqrt(1 - a * a)
    size = GRID_TRIALS
    levels = [0, 1, 2, 4, 8, 16, 32]
    levels = [m for m in levels if m <= lag]
    wrong = np.empty((len(levels), size), dtype=bool)
    # A second evaluation forecasts the next observation in the same path
    # with a pair of independently trained, sign-coupled ridge predictors.
    # Its regressor is outside the identification pairs only for m < lag.
    eligible = np.array([m for m in levels if m < lag])
    rolling = np.empty((len(eligible), size))
    if np.min(fits) <= 0 or size % len(fits):
        raise ValueError("Expected positive slope estimates and equal group sizes.")
    slopes = np.tile(fits, size // len(fits))
    # Generate the entire first and second block, including unused observations.
    # No response from the fresh evaluation below is available to this decision.
    for start in range(0, size, 5000):
        sl = slice(start, min(size, start + 5000))
        batch = sl.stop - start
        path = rng.normal(size=(batch, 2 * lag))
        path[:, lag:] = sign * a * path[:, :lag] + sigma * path[:, lag:]
        products = np.cumsum(path[:, :lag] * path[:, lag:], axis=1)
        wrong[0, sl] = rng.integers(2, size=batch).astype(bool)
        wrong[1:, sl] = sign * products[:, np.asarray(levels[1:]) - 1].T < 0
        y_next = path[:, lag + eligible]
        mu = sign * path[:, eligible] * slopes[sl, None]
        gap = crps(y_next, -mu, sigma) - crps(y_next, mu, sigma)
        rolling[:, sl] = gap.T * wrong[: len(eligible), sl]
    u = rng.normal(size=size)
    y = sign * a * u + sigma * rng.normal(size=size)
    contrast = crps(y, -sign * a * u, sigma) - crps(y, sign * a * u, sigma)
    fresh = [
        summarize(lag, a, sign, m, z, z * contrast) for m, z in zip(levels, wrong, strict=True)
    ]
    validation = []
    delta = np.array([risk(a, -b) - risk(a, b) for b in fits])
    for m, draws in zip(eligible, rolling, strict=True):
        target = probability(a, m) * delta.mean()
        by_fit = draws.reshape(-1, len(fits))
        se = sqrt(by_fit.var(axis=0, ddof=1).mean() / size)
        if np.count_nonzero(draws) >= 30 and abs(draws.mean() - target) > 7 * se:
            raise AssertionError((lag, a, m, "next observation", target, draws.mean()))
        validation.append(
            dict(
                lag=lag,
                a=a,
                sign=sign,
                pairs=m,
                trials=size,
                excess_theory=target,
                excess_mc=draws.mean(),
                excess_se=se,
            )
        )
    return fresh, validation


def archived_comparison():
    """An observational comparison, separate from the checks of the two proofs."""
    root = HERE.parent / "data"
    runs = read_csv(root / "run_statistics.csv")
    ckpt = read_csv(root / "checkpoint_statistics.csv")
    scores = read_csv(root / "task_ratios.csv")
    main = {(int(z["series"]), z["generator"]): z["run"] for z in runs if z["init_seed"] == "0"}
    gens = sorted({g for _, g in main})
    tasks = sorted({z["config"] for z in scores})
    if (len(gens), len(tasks), len(main)) != (11, 55, 22):
        raise ValueError("Expected the two primary eleven-generator runs and 55 tasks.")
    curves = {(z["run"], float(z["fraction"])): z for z in ckpt}
    crps = {(z["run"], z["config"]): float(z["crps_ratio"]) for z in scores}
    secants, slopes, source, gain = [], [], [], []
    for g in gens:
        small, large = main[1, g], main[2, g]
        early, late = curves[small, 0.5], curves[small, 1.0]
        m, n = int(early["n_windows"]), int(late["n_windows"])
        if (m, n, int(curves[large, 1.0]["n_windows"])) != (999424, 1999872, 39999488):
            raise ValueError("Unexpected pilot budgets.")

        def nll(z):
            return float(z["final_loss_nats_per_point"])

        secants.append(
            1e6 * (float(late["area_mnats"]) - float(early["area_mnats"])) / (64 * (n - m))
        )
        slopes.append((nll(early) - nll(late)) / log(n / m))
        source.append(nll(late) - nll(curves[large, 1.0]))
        gain.append([log(crps[small, j] / crps[large, j]) for j in tasks])
    s = np.array(secants)
    v = np.asarray(gain)
    np.testing.assert_array_equal(rankdata(s), rankdata(slopes))
    i, j = np.triu_indices(len(s), 1)
    products = (s[i] - s[j])[:, None] * (v[i] - v[j])
    if np.any(products == 0):
        raise ValueError("Pair counts assume no ties.")
    rho = [np.corrcoef(rankdata(s), rankdata(col))[0, 1] for col in v.T]
    return dict(
        n_sources=len(gens),
        n_tasks=len(tasks),
        rho_source=float(np.corrcoef(rankdata(s), rankdata(source))[0, 1]),
        mean_rho_transfer=float(np.mean(rho)),
        agreed=int((products > 0).sum()),
        pairs=products.size,
        same_rank_as_nll_slope=True,
    )


def main():
    DATA.mkdir(exist_ok=True)
    pilot, rows = original_run()
    save_csv("pilot.csv", rows)
    trials, paths, next_step = [], [], []
    for lag, a in GRID:
        key = [SEED, lag, round(100 * a)]
        for rep in range(REPEATS):
            rng = np.random.default_rng([*key, 0, rep])
            blocks = trajectory(rng, lag, a, PREFIXES)
            paths.append(dict(lag=lag, a=a, rep=rep, **paired_areas(blocks, a, rng)))
        fits = [row["last_positive_fit"] for row in paths[-REPEATS:]]
        for sign in (-1, 1):
            rng = np.random.default_rng([*key, 1, sign + 1])
            fresh, validation = history_run(rng, lag, a, sign, fits)
            trials.extend(fresh)
            next_step.extend(validation)
    save_csv("paired_paths.csv", paths)
    save_csv("histories.csv", trials)
    save_csv("next_step.csv", next_step)
    summary = {
        "seed": SEED,
        "pilot": pilot,
        "pairs_of_paths": len(paths),
        "prefixes_checked": len(paths) * PREFIXES,
        "median_control_max_gap": float(
            np.median([z["control_max_population_area_gap"] for z in paths])
        ),
        "strata": len(trials),
        "history_trials": len(GRID) * 2 * GRID_TRIALS,
        "max_abs_error_difference": max(abs(z["error_theory"] - z["error_mc"]) for z in trials),
        "max_abs_excess_difference": max(abs(z["excess_theory"] - z["excess_mc"]) for z in trials),
        "next_step_strata": len(next_step),
        "max_abs_next_difference": max(abs(z["excess_theory"] - z["excess_mc"]) for z in next_step),
        "archive": archived_comparison(),
    }
    contents = json.dumps(summary, indent=2, allow_nan=False)
    (DATA / "summary.json").write_text(contents + "\n", encoding="utf-8")
    print(contents)


if __name__ == "__main__":
    main()
