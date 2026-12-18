"""Build the technical report's figure from a Waveform CPU run."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

INK = "#203950"
MUTED = "#526578"
RULE = "#b6c3cf"
GRID = "#e6ebf0"
HISTORY = "#285b86"
TARGET = "#a55533"
LINE = "#1e655e"
OUTSIDE = "#8897a4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "pdf.fonttype": 42,
})


def make_quickstart(results, out):
    """Draw the selected window and its run's losses, without a training job."""
    from episynth.generators import Waveform
    from episynth.windows import WindowSpec, make_windows, window_uniforms

    config = json.loads((HERE / "examples" / "prequential.json").read_text(encoding="utf-8"))
    record = json.loads(results.read_text(encoding="utf-8"))
    trace = record["prequential_curve"]
    spec = WindowSpec(**config["spec"])
    seeds = np.array([config["train"].get("first_seed", 0)])
    assert record["examples"]["prequential"]["n_windows"] == config["train"]["n_windows"]
    assert (trace["horizon"], trace["batch_size"]) == (spec.horizon, config["train"]["batch_size"])
    y = Waveform(length=spec.series_length).generate(seeds)
    window = make_windows(y, seeds, spec)
    history = int(window.context_length[0])
    starts = spec.series_length - history - spec.horizon + 1
    # The same seeded crop rule used by make_windows, before adding noise.
    start = min(int(window_uniforms(seeds, 1, 1)[0, 0] * starts), starts - 1)
    split, stop = start + history, start + history + spec.horizon
    x = np.arange(1, spec.series_length + 1)

    batches = np.asarray(trace["loss_nats_per_window"], dtype=float)
    floor = float(trace["heldout_nats_per_window"])
    batch_index = np.arange(1, len(batches) + 1)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.10, 3.02))
    fig.subplots_adjust(left=.120, right=.97, top=.87, bottom=.16, hspace=.96)
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=.65)
        axis.tick_params(labelsize=8.4, length=3, width=.65)

    ax.axvspan(start + .5, split + .5, color="#eaf2f9", linewidth=0)
    ax.axvspan(split + .5, stop + .5, color="#fbefe8", linewidth=0)
    ax.plot(x, y[0], color=OUTSIDE, linewidth=.8)
    ax.plot(x[start:split], y[0, start:split], color=HISTORY, linewidth=1.25, label="History")
    ax.plot(x[split:stop], y[0, split:stop], color=TARGET, linewidth=1.25, label="Target")
    ax.set(xlim=(.5, spec.series_length + .5), xticks=[1, 16, 32, 48, 64], ylabel="Value")
    ax.set_xlabel("Observation index", labelpad=1)
    ax.set_title("(a) First training window", loc="left", fontsize=9.5, fontweight="semibold")
    ax.legend(loc="upper right", bbox_to_anchor=(1., 1.42), frameon=False, ncol=2,
              fontsize=8.4, handlelength=1.45, borderaxespad=.06)

    bx.plot(batch_index, batches, color=LINE, linewidth=1.1, marker="o", markersize=2.7,
            label="Pre-update batch loss")
    bx.axhline(floor, color=MUTED, linestyle=(0, (3, 2)), linewidth=1.15,
               label="Final held-out EMA")
    bx.set(xlim=(.5, len(batches) + .5), xticks=[1, 8, 16, 24, 32], ylabel="Nats/window")
    bx.set_xlabel("Training batch", labelpad=1)
    bx.set_title("(b) Log loss during training", loc="left", fontsize=9.5, fontweight="semibold")
    bx.legend(loc="upper right", bbox_to_anchor=(1., 1.45), frameon=False, ncol=2,
              fontsize=8.15, handlelength=1.6, borderaxespad=.05)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "waveform_quickstart.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "data" / "example_results.json")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    make_quickstart(args.results, args.out)
