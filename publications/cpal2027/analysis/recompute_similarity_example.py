"""Compute Figure 1's actual neighbors, using the pinned generator checkout.

This is an illustration on a named archived M4 history, not a replay of the
benchmark aggregate. No future values are loaded.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from pycatch22 import catch22_all, feature_table
from scipy.spatial.distance import cdist

PAPER = Path(__file__).resolve().parents[1]
REFERENCE_PATH = "publications/article/feature_space/data/reference.json"
HISTORY_PATH = "publications/article/data/gift_eval_examples.json"
CHECKOUT_SHA = "009ccdbb566b8885c865c524abf56d1be0247412"
LENGTH, CANDIDATES, BANK_SIZE, DISPLAYED_RANKS = 128, 4096, 1024, 12
SEED_BASE = 2_000_000_000
CONFIG = "m4_monthly/M/short"
GENERATORS_TO_SHOW = {"ets": "ETS", "sde": "Switching OU"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_values(x, names):
    assert x.shape == (LENGTH,) and np.isfinite(x).all() and np.ptp(x) > 0
    z = (x - x.mean()) / x.std()
    result = catch22_all(z.tolist(), catch24=False, short_names=True, return_masked=True)
    assert result["short_names"] == names and np.isfinite(result["values"]).all()
    return np.asarray(result["values"])


def recompute(repo, output):
    import subprocess
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert commit == CHECKOUT_SHA, ("Check out the pinned archive first", CHECKOUT_SHA)
    assert version("pycatch22") == "1.0.2"
    sys.path.insert(0, str(repo / "src"))
    from episynth.generators import GENERATORS

    history = repo / HISTORY_PATH
    reference = repo / REFERENCE_PATH
    record = json.loads(history.read_text())
    item = next(e for e in record["examples"] if e["config"] == CONFIG and e["row_index"] == 0)
    x = np.asarray(item["values"][-LENGTH:], dtype=float)
    names = [row["short_name"] for row in feature_table()]
    scaler = json.loads(reference.read_text())
    mu, sd = map(np.asarray, (scaler["mean"], scaler["sd"]))
    assert names == scaler["features"] and len(names) == len(set(names)) == 22
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and np.min(sd) > 0

    def scale(vectors):
        return (vectors - mu) / sd / np.sqrt(len(names))

    x0 = feature_values(x, names)
    seeds = SEED_BASE + np.arange(CANDIDATES)
    result = {
        "description": "One illustrative raw M4 history with two re-created generator banks; "
        "not an archived per-task aggregate.",
        "length": LENGTH,
        "provenance": {
            "commit": commit,
            "history_path": HISTORY_PATH,
            "history_sha256": sha256(history),
            "scaler_path": REFERENCE_PATH,
            "scaler_sha256": sha256(reference),
            "scaler": {k: scaler[k] for k in ("features", "mean", "sd")},
            "numpy_version": np.__version__,
            "pycatch22_version": version("pycatch22"),
            "generator_protocol": "first 1024 nonconstant tails of 4096 float32 draws "
            "at length 1024, consecutive seeds from 2000000000",
            "distance": "cdist Euclidean after each series is z-scored, embedded with catch22, "
            "then standardized by the frozen real-history scaler and divided by sqrt(22)",
        },
        "real": {
            "name": "M4 Monthly", "config": item["config"], "item_id": item["item_id"],
            "row_index": item["row_index"], "history_end": item["history_end"],
            "values": x.tolist(), "features": x0.tolist(),
        },
        "banks": [],
    }
    for key, label in GENERATORS_TO_SHOW.items():
        draws = GENERATORS[key](length=1024).generate(seeds).astype(np.float32)
        tails = draws[:, -LENGTH:].astype(float)
        assert tails.shape == (CANDIDATES, LENGTH) and np.isfinite(tails).all()
        eligible = np.flatnonzero(np.ptp(tails, axis=1) > 0)[:BANK_SIZE]
        assert len(eligible) == BANK_SIZE
        feats = np.stack([feature_values(y, names) for y in tails[eligible]])
        distances = cdist(scale(x0[None, :]), scale(feats))[0]
        rank = np.argsort(distances, kind="stable")[:DISPLAYED_RANKS]
        fifth = rank[4]
        assert distances[fifth] == np.partition(distances, 4)[4]
        top = [
            {"rank": i, "distance": float(distances[j]), "seed": int(seeds[eligible[j]]),
             "features": feats[j].tolist()}
            for i, j in enumerate(rank, 1)
        ]
        result["banks"].append({
            "id": key,
            "name": label,
            "size": BANK_SIZE,
            "raw_candidates": CANDIDATES,
            "feature_bank_sha256": hashlib.sha256(feats.astype("<f8").tobytes()).hexdigest(),
            "nearest": top,
            "fifth_neighbor_values": tails[eligible[fifth]].tolist(),
        })
        print(label, "5th is seed", top[4]["seed"], "distance", top[4]["distance"])
        print("ranks 1–12:", np.array2string(distances[rank], precision=5))
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help=f"full experiment checkout pinned to {CHECKOUT_SHA}")
    p.add_argument("--output", type=Path, default=PAPER / "data/method-example.json")
    args = p.parse_args()
    recompute(args.archive.resolve(), args.output)
