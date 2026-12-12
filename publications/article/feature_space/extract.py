"""Rebuild catch22 features from local GIFT-Eval and held-out generated trajectories."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pycatch22 import catch22_all, feature_table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "build"
sys.path.insert(0, str(ROOT / "src/episynth/evaluation"))
from gift_eval import SHORT_CONFIGS, GiftDataset  # noqa: E402

LENGTHS = (13, 16, 32, 64, 128, 256, 512)
GENS = [
    "arima",
    "chaotic",
    "ets",
    "fbm",
    "garch",
    "kernelsynth",
    "sde",
    "stepfunction",
    "timesynth",
    "tsi",
    "waveform",
]

COLS = [item["short_name"] for item in feature_table()]
assert len(set(COLS)) == 22


def reference(gift):
    rng = np.random.default_rng(420)
    rows = []
    for name in SHORT_CONFIGS:
        ds = GiftDataset(gift, name)
        cut = ds.prediction_length * ds.windows
        n = 0
        for i in rng.permutation(len(ds.series)):
            y = ds.series[i][1]
            end = len(y) - cut
            if end < 13:
                continue
            size = max(t for t in LENGTHS if t <= end)
            x = y[end - size : end].astype(float)
            ok = np.isfinite(x)
            if ok.mean() < 0.8:
                continue
            if not ok.all():
                x = np.interp(np.arange(size), np.flatnonzero(ok), x[ok])
            rows.append((ds.config, int(i), size, x))
            n += 1
            if n == 300:
                break
        del ds
    audit = pd.DataFrame(
        [(a, c, np.ptp(x) == 0) for a, b, c, x in rows],
        columns=["config", "length", "constant"],
    )
    assert len(audit) == 8371 and audit.constant.sum() == 156
    audit.groupby("config").agg(selected=("length", "size"), constant=("constant", "sum")).to_csv(
        OUT / "real_sample.csv"
    )
    return [(a, b, c, x) for a, b, c, x in rows if np.ptp(x) > 0]


def compute(job):
    syn, g, batch = job
    if g != "real":
        x = np.load(syn / f"{g}.npy")[:, -batch:].astype(float)
        assert x.shape == (4096, batch) and np.isfinite(x).all()
        indices = np.flatnonzero(np.ptp(x, axis=1) > 0)
        info = (g, batch, len(x) - len(indices))
        assert len(indices) >= 2048
        rows = [("", int(i), batch, x[i]) for i in indices[:2048]]
    else:
        info = None
        rows = batch
    result = []
    for j, (name, i, t, x) in enumerate(rows):
        z = (x - x.mean()) / x.std()
        f = catch22_all(z.tolist(), catch24=False, short_names=True, return_masked=True)
        assert f["short_names"] == COLS and np.isfinite(f["values"]).all()
        mask = sum(int(v) << k for k, v in enumerate(f["masked"]))
        result.append([g, name, i, t, j // 1024 if g != "real" else -1, mask, *f["values"]])
    return info, result


def generate():
    sys.path.insert(0, str(ROOT / "src"))
    from episynth.generators import GENERATORS

    syn = OUT / "synth"
    syn.mkdir(parents=True, exist_ok=True)
    seeds = 2_000_000_000 + np.arange(4096)
    for g in GENS:
        np.save(syn / (g + ".npy"), GENERATORS[g](length=1024).generate(seeds).astype(np.float32))
    return syn


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gift", type=Path)
    cli.add_argument(
        "--synth", type=Path, help="Use archived arrays instead of generating new ones"
    )
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    syn = args.synth or generate()
    pd.DataFrame(feature_table()).to_csv(OUT / "features.csv", index=False)
    real = reference(args.gift)
    print("real", len(real), flush=True)
    jobs = [(syn, "real", real[i : i + 512]) for i in range(0, len(real), 512)]
    jobs += [(syn, g, t) for t in LENGTHS for g in GENS]
    data, audits = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (info, block) in enumerate(pool.map(compute, jobs)):
            if info:
                audits.append(info)
            data.extend(block)
            if i % 10 == 0:
                print(i, len(data), flush=True)
    pd.DataFrame(audits, columns=["source", "length", "constant"]).to_csv(
        OUT / "synth_sample.csv", index=False
    )
    df = pd.DataFrame(data, columns=["source", "config", "row", "length", "block", "mask", *COLS])
    df.to_csv(
        OUT / "catch22.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
    )
    print(df.groupby("source")["mask"].apply(lambda x: (x != 0).mean()))


if __name__ == "__main__":
    main()
