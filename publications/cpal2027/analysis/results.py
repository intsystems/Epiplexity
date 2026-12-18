"""Reproduce the paper from the saved training and forecast summaries."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
PAPER = BASE.parent
DATA = PAPER / "data" / "archive"
OUT = PAPER / "build" / "results"
LABELS = {
    "arima": "ARIMA",
    "chaotic": "Chaotic",
    "ets": "ETS",
    "fbm": "fBm",
    "garch": "GARCH",
    "kernelsynth": "KernelSynth",
    "sde": "Switching OU",
    "stepfunction": "StepFunction",
    "timesynth": "TimeSynth",
    "tsi": "TSI",
    "waveform": "Waveform",
}
GEN = list(LABELS)


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    runs = read("run_statistics").query("init_seed==0").copy()
    scores = read("task_ratios").merge(
        runs[["series", "generator", "run"]],
        on=["series", "generator", "run"],
        validate="many_to_one",
    )
    assert len(scores) == 2 * 55 * 11 and len(runs) == 22
    first, last = [d.set_index("generator").loc[GEN] for _, d in runs.groupby("series")]
    assert np.all(first.n_windows == 1999872) and np.all(last.n_windows == 39999488)
    tasks = pd.Index(sorted(scores.config.unique()))
    assert len(tasks) == 55

    def grid(df, field):
        z = df.pivot(index="config", columns="generator", values=field).loc[tasks, GEN].to_numpy()
        assert z.shape == (55, 11) and np.isfinite(z).all()
        return z

    nll, crps = [
        np.stack([grid(df, col) for _, df in scores.groupby("series")])
        for col in ["nll_nats_per_point", "crps_ratio"]
    ]
    assert (crps > 0).all()
    np.testing.assert_allclose(
        np.exp(np.log(crps).mean(1)), np.array([first.crps_geo, last.crps_geo])
    )
    checkpoint = read("checkpoint_statistics")
    short_mid = checkpoint.query("series==1 and fraction==.5").set_index("generator").loc[GEN]

    def extra(table, col):
        df = read(table).query("series==1 and init_seed==0").set_index("generator").loc[GEN]
        for field in ("run", "n_windows"):
            assert (first[field] == df[field]).all()
        np.testing.assert_allclose(first.crps_geo, df.crps_geo)
        return df[col]

    estimates = pd.DataFrame(index=first.index)
    estimates["area"] = first.area_ema_mnats
    estimates["kl"] = extra("requential_vs_crps_2m", "estimated_kl_bits") * np.log(2) / 1e6
    estimates["early_drop"] = short_mid.final_loss_nats_per_point - first.final_ema_nats_per_point
    estimates["history_bits"] = extra("v_information_vs_crps", "v_information_bits_per_window") * np.log(2)
    estimates["own_gain"] = first.final_ema_nats_per_point - last.final_ema_nats_per_point
    estimates["q25"], estimates["median"], estimates["q75"] = np.quantile(
        nll[0] - nll[1], [0.25, 0.5, 0.75], axis=0
    )
    estimates["gift_improved"] = np.sum(nll[0] > nll[1], axis=0)
    estimates["crps_small"] = first.crps_geo
    estimates["crps_large"] = last.crps_geo
    estimates["area_long"] = last.area_ema_mnats
    estimates["area_change"] = estimates.area_long - estimates.area
    estimates["raw_shift_fraction"] = (
        last.area_ema_mnats - last.area_raw_mnats
    ) / last.area_ema_mnats
    estimates["half_long"] = (
        checkpoint.query("fraction==.5 and series==2 and run in @last.run")
        .set_index("generator")
        .loc[GEN]
        .final_loss_nats_per_point
    )
    assert (estimates.half_long > last.final_ema_nats_per_point).all()
    assert (estimates.half_long < last.final_raw_nats_per_point).all()
    assert (estimates.area_change > 0).all() and (estimates.own_gain > 0).all()
    gain = pd.DataFrame(nll[0] - nll[1], index=tasks, columns=GEN)
    cg = pd.DataFrame(np.log(crps[0] / crps[1]), index=tasks, columns=GEN)
    frames = []
    for i, g in enumerate(GEN):
        frames.append(
            pd.DataFrame(
                {
                    "task": tasks,
                    "dataset": tasks.str.split("/").str[0],
                    "frequency": tasks.str.split("/").str[1],
                    "generator": g,
                    "loss_short": nll[0, :, i],
                    "loss_long": nll[1, :, i],
                    "gain": gain[g].values,
                    "crps_short": crps[0, :, i],
                    "crps_long": crps[1, :, i],
                    "log_crps_gain": cg[g].values,
                }
            )
        )
    long = pd.concat(frames, ignore_index=True)
    long.to_csv(OUT / "tasks.csv", index=False)
    assert (gain.max() > 0.1).all() and (gain.min() < -0.1).all()
    assert ((gain > 0) & (cg > 0)).any().all() and ((gain < 0) & (cg < 0)).any().all()
    assert (gain.max(axis=1) > 0).all() and (gain.min(axis=1) < 0).all()
    estimates["both_better"] = ((gain > 0) & (cg > 0)).sum()
    estimates["both_worse"] = ((gain < 0) & (cg < 0)).sum()
    estimates = estimates.sort_values("area_change", ascending=False)
    estimates.to_csv(OUT / "generators.csv")
    print(
        "Both scores",
        estimates.both_better.sum(),
        estimates.both_worse.sum(),
        "log loss",
        estimates.gift_improved.sum(),
    )
    print(
        "Median fraction of long area due to choice of final weights",
        estimates.raw_shift_fraction.median(),
    )
    print(
        "Saugeen",
        long.query("generator=='sde' and dataset=='saugeen'").round(4).to_string(index=False),
    )
    comparisons = []
    for key in ["area", "kl", "early_drop", "area_change", "history_bits"]:
        x = estimates[key].loc[GEN]
        y = estimates.own_gain.loc[GEN]
        comparisons.append(
            {
                "quantity": key,
                "simulations": spearmanr(x, y).statistic,
                "real": gain.corrwith(x, method="spearman", axis=1).mean(),
                "crps": cg.corrwith(x, method="spearman", axis=1).mean(),
            }
        )
    compare = pd.DataFrame(comparisons)
    compare.to_csv(OUT / "associations.csv", index=False)
    print(compare.round(3).to_string(index=False))
    print("Prequential and requential", spearmanr(estimates.area, estimates.kl).statistic)
    records = []
    for eps in [0, 0.01, 0.05, 0.1]:
        grouped = long.groupby(["dataset", "generator"])
        for (dataset, gen), z in grouped:
            if len(z) < 2:
                continue
            plus = z.gain > eps
            minus = z.gain < -eps
            records.append(
                {
                    "threshold": eps,
                    "dataset": dataset,
                    "generator": gen,
                    "frequencies": len(z),
                    "mixed": plus.any() and minus.any(),
                    "joint": (plus & (z.log_crps_gain > 0)).any()
                    and (minus & (z.log_crps_gain < 0)).any(),
                }
            )
    multi = pd.DataFrame(records)
    multi.to_csv(OUT / "frequencies.csv", index=False)
    main_rows = multi.query("threshold==0")
    print("Tasks on multiple grids", main_rows.frequencies.sum() // 11)
    print(multi.groupby("threshold").agg({"mixed": "sum", "joint": "sum", "dataset": "size"}))
    assert (
        main_rows.dataset.nunique() == 15
        and main_rows.mixed.sum() == 92
        and main_rows.joint.sum() == 61
    )
    with (PAPER / "data" / "rows.tex").open("w", encoding="utf-8") as f:
        for name, row in estimates.iterrows():
            print(
                " & ".join(
                    [
                        LABELS[name],
                        f"{row.area:.1f}",
                        f"{row.kl:.2f}",
                        f"{row.area_long:.1f}",
                        f"{row.own_gain:.3f}",
                        f"{row['median']:.3f}",
                        f"{row.both_better:.0f}",
                        f"{row.both_worse:.0f}",
                    ]
                )
                + r"\\",
                file=f,
            )


if __name__ == "__main__":
    main()
