# episynth run results (October 19–20, 2026)

This archive contains the two training series for the time-series track. They
compare the prequential epiplexity of 11 synthetic generators with Moirai-Small
performance on short-horizon GIFT-Eval tasks. The archive includes run configs,
per-step training curves, held-out losses by checkpoint, GIFT-Eval task summaries,
analysis tables, and figures. Per-window loss vectors (up to 160 MB per run) are
attached to the GitHub release `results-2026-10-19`. Checkpoints and per-window
GIFT-Eval metrics are available on request from object storage.

Both series follow the same protocol. Moirai-Small trains from scratch on each
of the eleven Mix, Don't Pick generators. It uses three mixture components,
patch size 32, a context of up to 512 points from the GIFT-Eval length table,
horizon 64, and dequantization of 10⁻³. The trainer logs each window's loss before
updating on its batch. We compare excess loss above the final loss (prequential
epiplexity) with performance on 55 short-horizon GIFT-Eval tasks. Training uses
AdamW with uni2ts parameter groups, learning rate 10⁻³ after 200 warmup steps,
an EMA time constant of 2% of the steps, bf16 with `torch.compile`, 100,000
held-out windows starting at seed 10⁹, and a batch size of 1,024.

| Series | Directory | Windows per generator | Steps | Series source | GPUs |
|---|---|---|---|---|---|
| 1 | `series1_2026-10-19/` | 1,999,872 | 1,953 | Precomputed corpora of 2 million series | RTX 4090 |
| 2 | `series2_2026-10-19/` | 39,999,488 | 39,062 | Process pool on demand, except a precomputed KernelSynth corpus on A100 (float64) | RTX 4090, A100 |

Both series use the same window seeds. Series 1 matches the first 2 million
windows of series 2.

## Multi-seed replication

The [December 17 tables and plots] cover 11 generators, two budgets, and initialization seeds 0, 1, and 2.
The two scatter plots use `measurements.csv`.
The other plots use `variation.csv`, `agreement.csv`, and `correlations.csv`.
Run from the repository root with NumPy, pandas, SciPy, and Matplotlib to render the five PNG and PDF pairs into a new directory.

```bash
scripts=experiments/episynth/scripts
study=experiments/episynth/prequential-production-20261217
python "$scripts/prequential_analysis.py" "$study" --plot-to "$study/build/figures"
```

For a new GPU sweep, set `STORAGE` to the absolute path of the shared storage root containing the December corpora, KernelSynth shards, GIFT-Eval snapshot, and requential milestones.
Select a free GPU for replay.
The queue trains each budget separately, scores its EMA checkpoint on 55 tasks, and collects the tables and figures.
To resume after all workers exit, rerun the last command with the same `run` directory and checkout.

```bash
set -eu
scripts=experiments/episynth/scripts
export PYTHONPATH="$PWD/src:$PWD:$PWD/$scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
archive="${STORAGE:?Set STORAGE}/experiments/prequential-production-20261217"
run="$STORAGE/experiments/prequential-production-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run" "$run/checks" "$run/logs"
ln -s "$archive/corpora" "$run/corpora"
cp "$archive/checks/"{baseline,tree}.json "$run/checks/"
CUDA_VISIBLE_DEVICES=7 TORCHINDUCTOR_CACHE_DIR="$run/cache/gpu7/inductor" TRITON_CACHE_DIR="$run/cache/gpu7/triton" CUDA_CACHE_PATH="$run/cache/gpu7/cuda" python "$scripts/prequential_transfer.py" "$run" replay
python "$scripts/prequential_transfer.py" "$run" prepare
nohup python "$scripts/prequential_queue.py" "$run" >>"$run/logs/supervisor.log" 2>&1 </dev/null &
```

## Archive contents

```text
series<k>_<date>/
  runs/<prefix><generator>/
    run.json          Full run config (data, windows, model, training, context table)
    config.json       Configuration received by Trainer
    steps.csv         Every 50th step: step, windows_seen, nats_per_point, lr, grad_norm, seconds
    train_curve.csv   Each step: step, windows_seen, nats_per_point. The loss is the
                      pre-update mean over 1,024 windows, in nats per point (window loss / 64).
    heldout.jsonl     Checkpoint fractions 0.01…1: held-out loss for raw and EMA weights
                      at training precision and fp32, in nats_per_window and nats_per_point.
  eval/<prefix><generator>/summary.csv   GIFT-Eval short, 55 tasks, final checkpoint's EMA weights
  eval/seasonal_naive/summary.csv        Seasonal-naive forecast on the same windows
  analysis/
    epiplexity_variants.md          Spearman correlations for 15 estimators (all 11 generators
                                   and the subset without Chaotic and StepFunction)
    epiplexity_variants_subsets.md  Same analysis without Chaotic and Waveform
    figures/                      Figures for the series
    timesfm3_reference.json       Series 2: leaderboard TimesFM-3 relative to our seasonal-naive
                                 baseline, with task-by-task alignment checks
  gzip_baseline.json  Series 1: gzip compressibility per generator, in bytes per point
scripts/              Analysis scripts documented below
reference/gift_eval_leaderboard/   Published all_results.csv files for TimesFM-3 and Seasonal_Naive
                                   from SalesforceAIResearch/gift-eval (commit 4d5ab3f)
```

Run prefixes are `series_` in series 1 and `s2_` in series 2.
`s2_waveform_seed1` uses a second initialization seed to measure seed
sensitivity. `episynth.evaluation.metrics.aggregate` documents the columns
of `summary.csv`, including `scaled_crps` (sample-path CRPS scaled by the
historical seasonal-naive error), `MASE[0.5]`,
`mean_weighted_sum_quantile_loss` (leaderboard CRPS), interval coverage and
width, and `nll_per_point`.

Loss is in nats in the original series units with dequantization of 10⁻³.
Dequantization explains negative values for nearly deterministic generators
(Chaotic, TSI, and fBm). `episynth.analysis.run_area` computes
$A = \sum_i \ell_i - N L_{\mathrm{fin}}$ from `window_loss.f32` and
`heldout_ema_1.f32`.

## Large files

- GitHub release `results-2026-10-19` contains `series1_2026-10-19_window_losses.tar`
  (all series 1 runs) and `series2_2026-10-19_<generator>_window_losses.tar`
  (one run per archive). Each contains `window_loss.f32` (headerless float32
  losses in window order) and `heldout_<variant>_<fraction>.f32` (held-out
  window losses at checkpoints, final checkpoint only in series 1). Extract
  the files over the series directory, for example
  `tar -xf series2_2026-10-19_ets_window_losses.tar -C series2_2026-10-19/`.
- Checkpoints (`ckpt_<fraction>.pt` and `last.pt`), per-window GIFT-Eval
  metrics, and the 40-million-series KernelSynth corpus (164 GB) are
  available on request from Danila Chernousov's object storage.

## Analysis scripts

Install the package or set `PYTHONPATH=src`, and install `matplotlib`,
`scipy`, and `pandas`. The series directory contains `runs/` and `eval/`.
Area calculations also require the extracted `window_loss.f32` and
`heldout_*.f32` files. The `SERIES_PREFIX` environment variable sets the
run prefix and defaults to `series_`.

- `series_analysis.py <series> [gzip_baseline.json]` summarizes areas, final
  losses, forecast accuracy, and correlations.
- `epiplexity_variants.py <series> <out.md>` compares 15 estimators against
  five performance measures. `variants_subset.py` performs the same analysis
  with exclusions from `EXCLUDE=chaotic,waveform`.
- `corr_vs_windows.py <series> <figures>` correlates checkpoint estimates
  with final forecast performance.
- `series_figures2.py <series> <figures>` plots ratios to the naive baseline
  versus area and shades excess area on the training curves.
  `series_figures3.py` compares three x-axis definitions.
  `series_figures4.py <series> <figures> <reference/gift_eval_leaderboard>`
  adds regression lines and the TimesFM-3 reference.
- `timesfm_reference.py <series> <reference/gift_eval_leaderboard> [prefix]`
  checks agreement with the leaderboard's seasonal-naive results by task and
  computes TimesFM-3 ratios to that baseline.
- `gzip_baseline.py <corpora> [n]` and `verify_corpora.py <corpora> [n]`
  operate on corpora on the training machine. `bundle_results.py <series>
  <prefix> <destination>` assembles this archive.

## Protocol deviations recorded in the data

- Series 2, KernelSynth. The run failed at the first checkpoint due to an error
  collecting the held-out set. It resumed from `last.pt` at step 390, preserving
  the training trajectory by construction. The 0.01 entry in `heldout.jsonl`
  was recovered from `ckpt_0.01.pt`.
- Series 2, TimeSynth. We rewrote the generator to batch across series after
  the per-series version ran at one step per second. A test verifies bit-for-bit
  agreement with the per-series implementation.
- Series 2, KernelSynth. The corpus was built on GPU using float64 Cholesky
  decomposition. The CPU path differs only in the decomposition's rounding.
- Series 2, Waveform. The geometric-mean CRPS ratio is 1.373 because one
  `bitbrains_rnd` forecast diverged. For `s2_waveform_seed1` the ratio is
  0.972. The median and rank are robust.

## V-information versus archived CRPS

Each of the 23 measurements pairs two new Moirai fits with the published CRPS ratio for the same generator, budget, and initialization.
The conditional and context-free predictors share training windows and target normalization.
The CSV reports predictive V-information in bits per window and the paired test standard error conditional on the selected fits.

Run the GPU sweep on Linux from the repository root. The launcher relies on
POSIX file locks and process groups. Set the wall-time allowance to match
your allocation:

```bash
export PYTHONPATH=src
export ROOT=/home/jovyan/shares/SR008.fs2/kazachkovdi/side-projects/epiplexity-v-information
python experiments/episynth/scripts/run_v_information_transfer.py --root "$ROOT" --gpus 0,1,2,3,4,5,6,7 --hours 12
```

The launcher prepares configs, builds the shared KernelSynth corpus, fits both branches per run, and writes the PDF, PNG, and source CSV to `$ROOT/results/`.
When the CPU quota permits, up to two low-priority CPU jobs prepare train-only normalization for upcoming fits.
During a fit’s CPU normalization pass, its GPU can generate a short KernelSynth shard.
A shard that overlaps the start of training runs to completion.
Once the queue drains, an idle GPU can fit the conditional 40M fBm branch alongside the context-free branch, including during another run’s CPU normalization pass.
The runner publishes the completed branch under the run directory with an exclusive symlink and records its actual CPU worker count in the branch config.
Run the same command with the remaining allocation to resume from completed shards and checkpoints.
To regenerate the figure from the paired losses, run `python experiments/episynth/scripts/v_information_transfer.py plot --root "$ROOT"`.
The `prepare` and `plot` commands also work on Windows.

## Requential model length versus archived CRPS

The horizontal coordinate sums the pre-update EMA teacher/student log likelihood ratios over coded forecast windows, in bits per trained student.
The vertical coordinate is the archived geometric mean of the CRPS ratios on the same 55 transfer tasks as the V-information figure.
Both panels use the archive's initialization, generator, window distribution, and real training budget.
Projection recovery counts toward that budget and sends zero messages.
The eight repeated teacher draws per message supply the Monte Carlo standard error and the separate plug-in overhead in the CSV.

### Launch a replication sweep

Use the repository's Python environment on Linux and put each replication in a fresh output directory.
This example prepares the archived protocol for initialization seeds 0, 1, and 2 at both budgets.
Change the seed list or add manifest entries to vary other seeds, generators, or budgets.
KernelSynth uses separate trajectories because the original small and large runs use different corpus configurations.

```bash
export EPISYNTH_STORAGE=/home/jovyan/shares/SR008.fs2/kazachkovdi/side-projects
export REQ_ARCHIVE="$EPISYNTH_STORAGE/epiplexity-requential-transfer"
export REQ_OUT="$(mktemp -d "$EPISYNTH_STORAGE/requential-multiseed.XXXXXX")"
export PYTHONPATH=src:experiments/episynth/scripts
export TORCHINDUCTOR_CACHE_DIR="$REQ_OUT/cache/gpu0/inductor"
export TRITON_CACHE_DIR="$REQ_OUT/cache/gpu0/triton"
python - <<'PYTHON'
import json
import os
from pathlib import Path

from v_information_transfer import LARGE, SMALL, kernel_parts

storage = Path(os.environ["EPISYNTH_STORAGE"])
original = storage / "epiplexity-v-information/data/kernelsynth"
public = Path(os.environ["REQ_ARCHIVE"]) / "data/kernelsynth"
root = Path("experiments/episynth")
runs = []
for template in sorted(root.glob("series*_2026-10-19/runs/*/run.json")):
    base = json.loads(template.read_text())
    generator = base["data"]["generator"]
    budget = base["train"]["n_windows"]
    if base["train"]["init_seed"] != 0 or (budget == SMALL and generator != "kernelsynth"):
        continue
    base["context_table"] = None
    base["estimator"] = "requential"
    base["estimator_config"] = {
        "public_first_seed": 100_000_000,
        "validation_first_seed": 10**9,
        "validation_windows": 100_000,
        "mc_repeats": 8,
        "sampling_seed": 0,
    }
    if generator == "kernelsynth":
        base["data"]["corpus"] = [
            str(original / str(start)) for start, _ in kernel_parts(budget)
        ] + [
            str(p.parent) for p in sorted(public.glob("*/manifest.json"))
            if int(p.parent.name) < 100_000_000 + budget
        ]
    budgets = [budget] if generator == "kernelsynth" else [SMALL, LARGE]
    for seed in (0, 1, 2):
        config = {**base, "train": {
            **base["train"], "init_seed": seed, "heldout_first_seed": 2 * 10**9,
        }}
        runs.append({
            "name": f"{template.parent.name}-init{seed}",
            "config": config,
            "milestones": budgets,
        })

(Path(os.environ["REQ_OUT"]) / "manifest.json").write_text(
    json.dumps({"runs": runs}, indent=2) + "\n"
)
PYTHON

# Run one named trajectory, including both milestones.
CUDA_VISIBLE_DEVICES=0 python experiments/episynth/scripts/requential_transfer.py \
  --root "$REQ_OUT" --manifest "$REQ_OUT/manifest.json" \
  --run s2_waveform-init2 --workers 4

# Run the whole manifest sequentially, through the small milestone only.
CUDA_VISIBLE_DEVICES=0 python experiments/episynth/scripts/requential_transfer.py \
  --root "$REQ_OUT" --manifest "$REQ_OUT/manifest.json" \
  --all --through 1999872 --workers 4
```

Omit `--through` to fit every declared milestone.
For parallel jobs, use one distinct `--run` and compiler cache per GPU, and share the manifest and output root.
The `config` field accepts an inline run config or a JSON path relative to the manifest.
Relative corpus and context-table paths resolve from the run config file, or from the manifest for inline configs.
Each trajectory lives under `runs/manifest-v1/<trajectory-id>`.
Repeat the command in the same software and backend environment to resume from periodic or milestone snapshots.
A milestone snapshot retains both learners and their optimizer states, including active teacher recovery.

### Score and join checkpoints

The native GIFT-Eval runner records the experiment ID and checkpoint SHA-256 in `evaluation.json`.
List checkpoint paths with `find "$REQ_OUT/runs/manifest-v1" -name student.pt` and use a fresh evaluation directory per milestone.

```bash
python -m episynth.evaluation.run --data "$GIFT_EVAL_DIR" --out "$EVAL_OUT" \
  --model moirai --checkpoint "$STUDENT_PT" --weights ema --device cuda \
  --forecast-seed 42
```

Supply one `experiment_id,checkpoint_sha256,crps_geo` CSV record per declared milestone.
Copy both identifiers from the evaluation manifest and compute `crps_geo` as the geometric mean of the per-task seasonal-naive CRPS ratios over the same tasks.
The join validates each student checkpoint and rejects missing, duplicate, or unexpected metrics.
To plot a subset of milestones, use a copy of the manifest with just those milestones and their trajectories.
Keep each run config intact to reuse its saved trajectory.

```bash
python experiments/episynth/scripts/requential_transfer.py \
  --root "$REQ_OUT" --manifest "$REQ_OUT/manifest.json" \
  --plot --metrics "$REQ_OUT/metrics.csv"
```

To read the historical direct-model comparison, run the plot command without a manifest and with a fresh output directory.

```bash
python experiments/episynth/scripts/requential_transfer.py --root "$REQ_ARCHIVE" --plot \
  --output "$REQ_OUT/archive-plot"
```

## Gotchas

- **Triton loads compiled kernels by file path.**
  Concurrent writers on the shared FUSE mount produced missing-file errors during compilation.
  The launcher gives each GPU a compiler cache under `$XDG_CACHE_HOME/episynth-compile`, with `~/.cache` as the fallback.
  Corpus shards and model checkpoints live under `$ROOT/data` and `$ROOT/runs`.

[December 17 tables and plots]: prequential-production-20261217/
