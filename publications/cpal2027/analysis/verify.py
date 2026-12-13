"""Cross-check the selected runs against the experiment repository."""

import sys

import numpy as np
import pandas as pd
from results import PAPER, read


def verify(repo):
    sys.path.insert(0, str(repo.resolve() / "publications" / "article"))
    import analyze_runs

    reference = pd.read_csv(
        repo / "experiments/episynth/reference/gift_eval_leaderboard/gift_eval_seasonal_naive.csv"
    )
    tasks = set(reference.dataset[reference.dataset.str.endswith("/short")])
    assert len(tasks) == 55 and set(read("task_ratios").config) == tasks
    runs = read("run_statistics").query("init_seed==0")
    scores = read("task_ratios")
    held = read("checkpoint_statistics")
    assert len(runs) == 22

    def check_frame(original, archived, index, fields):
        left = pd.DataFrame(original).set_index(index).sort_index()
        right = archived.set_index(index).sort_index()
        assert left.index.is_unique and left.index.equals(right.index)
        np.testing.assert_allclose(left[fields], right[fields], rtol=1e-12, atol=1e-13)

    for info in runs.itertuples():
        row, sc, ch, _ = analyze_runs.load_run(info.series, info.run)
        assert row["generator"] == info.generator and row["init_seed"] == 0
        for field in (
            "n_windows",
            "steps",
            "area_ema_mbits",
            "area_raw_mnats",
            "area_ema_mnats",
            "final_ema_nats_per_point",
            "crps_geo",
        ):
            np.testing.assert_allclose(row[field], getattr(info, field), rtol=1e-12)
        assert {v["config"] for v in sc} == tasks
        check_frame(
            sc,
            scores[scores.run == info.run],
            "config",
            ["nll_nats_per_point", "crps_ratio"],
        )
        check_frame(
            ch,
            held[held.run == info.run],
            "fraction",
            ["n_windows", "final_loss_nats_per_point", "area_mnats"],
        )
    print(
        f"Verified training curves, held-out checkpoints, log losses and CRPS ratios for {len(runs)} runs and {len(tasks)} tasks ({len(runs) * len(tasks)} evaluations)."
    )


if __name__ == "__main__":
    verify(PAPER.parents[1])
