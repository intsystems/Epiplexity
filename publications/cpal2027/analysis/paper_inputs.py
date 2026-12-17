"""Read the shared, published summaries used to reproduce the CPAL figures."""

from pathlib import Path

import pandas as pd

SHARED = Path(__file__).resolve().parents[2] / "article" / "data"
INPUTS = {
    "distances": SHARED.parent / "feature_space" / "data" / "distances.csv",
    "family_bootstrap": SHARED.parent / "feature_space" / "data" / "family_bootstrap.csv",
    "paired_paths": SHARED.parent / "temporal_identifiability" / "data" / "paired_paths.csv",
    "pilot": SHARED.parent / "temporal_identifiability" / "data" / "pilot.csv",
}


def read(name, **kwargs):
    if name == "task_families":
        path = SHARED.parent / "feature_space" / "data" / "by_task.csv"
        rows = pd.read_csv(path, usecols=["config", "family"], **kwargs)
        return rows.drop_duplicates().sort_values("config").reset_index(drop=True)
    return pd.read_csv(INPUTS.get(name, SHARED / f"{name}.csv"), **kwargs)
