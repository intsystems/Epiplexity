"""Compute feature distances without loading any training or evaluation scores."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler

for backend in ("PYTORCH", "JAX", "CUPY", "TENSORFLOW"):
    os.environ.setdefault("POT_BACKEND_DISABLE_" + backend, "1")
import ot  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 420
N_DIR = 256
SCALES = (1.0, 0.5, 2.0)


def directions(dim, seed=SEED):
    directions_a = np.random.default_rng(seed).standard_normal((N_DIR, dim))
    return (directions_a / np.linalg.norm(directions_a, axis=1)[:, None]).T


def sliced(sorted_a, sorted_b):
    """Integrate absolute differences of empirical quantile functions exactly."""
    n, m = len(sorted_a), len(sorted_b)
    edges = np.union1d(np.arange(n + 1) * m, np.arange(m + 1) * n)
    left = edges[:-1]
    costs = np.abs(sorted_a[left // m] - sorted_b[left // n]).mean(axis=1)
    return float(np.dot(np.diff(edges) / (n * m), costs))


def moments(dist, width):
    return np.array(
        [dist.mean(), *[np.exp(-0.5 * (dist / (width * q)) ** 2).mean() for q in SCALES]]
    )


def describe(x, width, directions_a, directions_b):
    return (
        x,
        moments(cdist(x, x), width),
        np.sort(x @ directions_a, axis=0),
        np.sort(x @ directions_b, axis=0),
    )


def measures(a, b, width):
    x, within_x, xp, xu = a
    y, within_y, yp, yu = b
    cross = cdist(x, y)
    diff = 2 * moments(cross, width) - within_x - within_y
    d2 = diff * np.array([1, -1, -1, -1])
    assert np.min(d2) > -1e-9
    energy, mmd, half, double = np.sqrt(np.maximum(d2, 0))
    # Costs are Euclidean, not squared. A singleton needs no transport solver.
    if len(x) == 1:
        w1 = cross.mean()
    else:
        w1, info = ot.emd2([], [], cross, log=True, numItermax=1000000, numThreads=1)
        if info["warning"] is not None:
            raise RuntimeError(info["warning"])
    near = np.partition(cross, 4, axis=1)[:, 4].mean()
    return near, w1, sliced(xp, yp), energy, mmd, half, double, sliced(xu, yu)


def rank_features(features, ref):
    # Mid-distribution function handles ties and discrete features.
    transformed = np.empty_like(features, dtype=float)
    for j in range(features.shape[1]):
        sorted_x = np.sort(features[ref, j])
        transformed[:, j] = (
            np.searchsorted(sorted_x, features[:, j], side="left")
            + np.searchsorted(sorted_x, features[:, j], side="right")
        ) / (2 * len(sorted_x))
    return transformed


def compute(path, workers, percentiles=False):
    df = pd.read_csv(path, float_precision="round_trip", low_memory=False)
    cols = list(df.columns[6:])
    assert len(cols) == 22
    real = df.source.eq("real")
    assert real.sum() == 8215 and df[real].config.nunique() == 55
    features = df[cols].to_numpy()
    assert np.isfinite(features).all()
    prefix = "percentile_" if percentiles else ""
    if percentiles:
        features = rank_features(features, real)
    scaler = StandardScaler().fit(features[real])
    z = scaler.transform(features) / np.sqrt(22)
    width = float(np.median(pdist(z[real]), overwrite_input=True))
    directions_a, directions_b = directions(22), directions(22, SEED + 1)
    metadata = dict(
        width=width,
        features=cols,
        mean=scaler.mean_.tolist(),
        sd=scaler.scale_.tolist(),
        seed=SEED,
        projections=N_DIR,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for length, group in df.groupby("length"):
            targets = {
                c: describe(z[a.index], width, directions_a, directions_b)
                for c, a in group[group.source == "real"].groupby("config")
            }

            def evaluate(item, length=length, targets=targets):
                (g, b), rows = item
                assert len(rows) == 1024
                synth = describe(z[rows.index], width, directions_a, directions_b)
                return [
                    (g, b, c, length, len(a[0]), *measures(a, synth, width))
                    for c, a in targets.items()
                ]

            banks = group[group.block >= 0].groupby(["source", "block"])
            for chunk in pool.map(evaluate, banks):
                records.extend(chunk)
            print(length, len(targets), len(records), flush=True)
    out = pd.DataFrame(
        records,
        columns=[
            "generator",
            "block",
            "config",
            "length",
            "n",
            "knn",
            "w1",
            "sw1",
            "energy",
            "mmd",
            "mmd_half",
            "mmd_double",
            "sw1_repeat",
        ],
    )
    assert np.isfinite(out.iloc[:, 5:].values).all()
    assert out.groupby(["generator", "block"]).n.sum().eq(8215).all()
    assert out.groupby(["config", "length"]).size().eq(22).all()
    DATA.mkdir(exist_ok=True)
    out.to_csv(DATA / (prefix + "by_length.csv"), index=False)
    (DATA / (prefix + "reference.json")).write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("features", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    compute(args.features, args.workers)
