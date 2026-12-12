"""A lower bound for W1, and a uniform coordinate transform fitted on real data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from distances import DATA, compute


def check(path):
    info = json.loads((DATA / "reference.json").read_text())
    df = pd.read_csv(path, low_memory=False, float_precision="round_trip")
    ref = df.source.eq("real").to_numpy()
    x = df[info["features"]].to_numpy()
    z = np.abs((x - info["mean"]) / info["sd"])
    idx = info["features"].index("embedding_dist")
    print(
        "max real / synthetic / other coordinates:",
        z[ref, idx].max(),
        z[~ref, idx].max(),
        np.delete(z, idx, axis=1).max(),
    )
    df["magnitude"] = z[:, idx] / np.sqrt(22)
    out = pd.read_csv(DATA / "by_length.csv")
    # For every coupling, E||X-Y|| >= |E|X_j| - E|Y_j||.
    out["real"] = out.set_index(["config", "length"]).index.map(
        df[ref].groupby(["config", "length"]).magnitude.mean()
    )
    out["synthetic"] = out.set_index(["generator", "block", "length"]).index.map(
        df[~ref].groupby(["source", "block", "length"]).magnitude.mean()
    )
    out["bound"] = (out.real - out.synthetic).abs()
    assert (out.bound <= out.w1 + 1e-8).all()
    table = out[["n", "block", "generator", "config"]].copy()
    for key in ["bound", "w1"]:
        table[key] = out.n * out[key]
    table = table.groupby(["block", "generator", "config"]).sum()
    table = table[["bound", "w1"]].div(table.n, axis=0).groupby(["block", "generator"]).mean()
    table["fraction"] = table["bound"] / table.w1
    table.to_csv(DATA / "coordinate_bound.csv")
    print(table.loc[0].round(5))
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("features", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    check(args.features)
    compute(args.features, args.workers, percentiles=True)
