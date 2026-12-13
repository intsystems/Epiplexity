"""Recompute the article analysis, supplementary experiments and figures."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in (
        "analyze_runs.py",
        "prepare_tables.py",
        "make_plots.py",
        "plot_coding_transfer.py",
        "temporal_identifiability/experiment.py",
        "temporal_identifiability/article_checks.py",
        "temporal_identifiability/render.py",
    ):
        subprocess.run(
            [sys.executable, str(HERE / script)], cwd=HERE, check=True
        )
