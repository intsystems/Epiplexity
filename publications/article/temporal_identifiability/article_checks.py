"""Check Theorems 1 and 2 of the main article and replay the OU endpoint comparison."""

import base64
import csv
import hashlib
import io
import json
import zipfile
from math import fsum, sqrt
from pathlib import Path

import numpy as np
from experiment import DATA, SEED, crps, save_csv
from scipy.stats import binom


def sparse_updates():
    """Process every window. Only a window with square index updates the estimate."""
    rng = np.random.default_rng([SEED, 2])
    p, reps = 0.75, 16384
    saved = np.zeros(reps, dtype=int)
    pre = np.zeros(reps)
    expected_pre = 0.0
    rows = []

    def loss(k):
        h = (np.arange(k + 1) + 1) / (k + 2)
        return float(binom.pmf(np.arange(k + 1), k, p) @ (-p * np.log(h) - (1 - p) * np.log1p(-h)))

    endpoint = loss(0)
    for k in range(1024):
        # With k saved transitions, predictions k^2+1 through (k+1)^2 are identical.
        # The last transition is retained. The remaining 2k only affect the log loss.
        h = (saved + 1) / (k + 2)
        last = rng.binomial(1, p, reps)
        correct = rng.binomial(2 * k, p, reps) + last
        pre -= correct * np.log(h) + (2 * k + 1 - correct) * np.log1p(-h)
        saved += last
        expected_pre += (2 * k + 1) * endpoint
        endpoint = loss(k + 1)
        if k + 1 not in (8, 16, 32, 64, 128, 256, 512, 1024):
            continue
        n = (k + 1) ** 2
        fitted = (saved + 1) / (k + 3)
        area = pre + n * (p * np.log(fitted) + (1 - p) * np.log1p(-fitted))
        expect = expected_pre - n * endpoint
        se = area.std(ddof=1) / sqrt(reps)
        if abs(area.mean() - expect) > 6 * se:
            raise AssertionError((n, area.mean(), expect, se))
        rows.append(
            dict(
                windows=n,
                updates=k + 1,
                trials=reps,
                exact_area=expect,
                mc_area=area.mean(),
                mc_se=se,
                exact_ratio=expect / sqrt(n),
            )
        )
    return rows


def mechanism_checks():
    """Enumerate all source optima, then score them on the same independent target data."""
    rng = np.random.default_rng([SEED, 3])
    weights = np.array([1, 2, 1, 2, 1, 2])
    density = np.array([4, 3, 2, 1, 0.5, 0.25])
    subsets = np.array([[(i >> j) & 1 for j in range(6)] for i in range(64)])
    costs = subsets @ weights
    gains = subsets @ (weights * density)
    # N = 2, variance = 1. The likelihood cost below omits the common oracle risk.
    for chosen, cost, gain in zip(subsets, costs, gains, strict=True):
        source_var = weights * np.where(chosen, 2.0, 0.5)
        mdl = costs + (1 - subsets) @ source_var
        np.testing.assert_array_equal(subsets[np.argmin(mdl)], chosen)
        # Test the non-nested bound for each ordered pair of feasible subsets.
        if 0 < chosen.sum() < len(weights):
            inv = max(0, density[chosen == 0].max() - density[chosen == 1].min())
            feasible = costs <= cost
            outside = subsets[feasible] @ (weights * (1 - chosen))
            if np.any(gains[feasible] - gain > inv * outside):
                raise AssertionError("Violation of the inversion bound.")
        if np.all(np.diff(chosen) <= 0):
            assert gain == gains[costs <= cost].max()

    size = 2**18
    x = rng.normal(size=(size, 6)) * np.sqrt(weights * density)
    y = x.sum(axis=1) + rng.normal(size=size)
    rows = []
    for index in [0, 1, 3, 7, 15, 31, 63, 56]:
        subset = subsets[index]
        mu = x @ subset
        observed = y**2 - (y - mu) ** 2
        scores = crps(y, mu, 1.0)
        exact = (sqrt(2 * (2 + gains[-1] - gains[index])) - 1) / sqrt(np.pi)
        se = observed.std(ddof=1) / sqrt(size)
        score_se = scores.std(ddof=1) / sqrt(size)
        if (
            abs(observed.mean() - gains[index]) > 6 * se
            or abs(scores.mean() - exact) > 6 * score_se
        ):
            raise AssertionError(index)
        rows.append(
            dict(
                subset="".join(map(str, subset)),
                cost=costs[index],
                trials=size,
                gain_theory=gains[index],
                gain_mc=observed.mean(),
                gain_se=se,
                crps_theory=exact,
                crps_mc=scores.mean(),
                crps_se=score_se,
            )
        )
    return rows


def ou_endpoints():
    """Read only the recorded CSVs in the executed E3B notebook. Never execute its cells."""
    path = (
        Path(__file__).resolve().parents[3] / "experiments/demos/E3B_replication_and_E2_pilot.ipynb"
    )
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    src = next(
        "".join(c["source"]) for c in cells if "packed=base64.b64decode" in "".join(c["source"])
    )
    packed = base64.b64decode(src.split('"""')[1])
    if (
        hashlib.sha256(packed).hexdigest()
        != "2700e6b5f475463a71780c88650439d3ff1bb01fb05381107cd92f30f42f75f0"
    ):
        raise ValueError("E3B archive changed. Check the data version.")
    rows = []
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:

        def read(name):
            return csv.DictReader(io.StringIO(archive.read("review/" + name).decode()))

        for seed in range(3):
            name = f"{seed}_256_long.csv"
            trace = [float(z["nll"]) for z in read("trace_" + name) if z["schedule"] == "flat"]
            assert len(trace) == 2**14
            pre = 1024 * fsum(trace)
            for z in read(name):
                tau = float(z["tau"])
                if int(z["N"]) != 2**24 or z["schedule"] != "flat" or tau not in (0, 8, 327.68):
                    continue
                endpoint = 2**24 * float(z["nll"])
                rows.append(
                    dict(
                        seed=seed,
                        tau=tau,
                        windows=2**24,
                        pre=pre,
                        final=endpoint,
                        area=pre - endpoint,
                    )
                )
    assert len(rows) == 9
    return rows


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, run in [
        ("sparse_updates", sparse_updates),
        ("mechanisms", mechanism_checks),
        ("ou_endpoints", ou_endpoints),
    ]:
        results = run()
        save_csv(name + ".csv", results)
        print(name, len(results), "rows")
