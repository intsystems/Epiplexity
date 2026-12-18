# episynth: A Python Library for Epiplexity Estimation and Synthetic Time Series Generation

[Read the report](main.pdf) · [LaTeX source](main.tex) · [Library repository](https://github.com/intsystems/episynth) · [Repository documentation](../../doc/source/index.rst)

**episynth** generates synthetic time series and implements prequential and
requential estimates of epiplexity. A Python adapter lets you supply your own
univariate series of equal length. The report walks through a CPU training
run and shows how to recompute its estimate from two saved loss files.
Predictive V-information is reported separately: it measures the gain in
forecast log loss from access to history for a chosen family of predictors.

## Start with the CPU example

Clone the repository and install the package. From its root:

~~~sh
python -m pip install -e .
python -m episynth.train \
    --config publications/technical_report/examples/prequential.json \
    --out build/waveform-cpu
~~~

The input configuration generates 256 Waveform training windows, with 16 or
32 history points followed by 16 target points. It scores the final EMA
predictor on 128 independent windows. The published CPU run returned
approximately 1,484.53 bits for the prequential excess (5.80 bits/window).
Use a new output path for a new run. Use the same path with matching settings
only to continue an existing run.

Recompute the score without training:

~~~python
from episynth.estimators.prequential import PrequentialEstimator

result = PrequentialEstimator(variant="ema").from_run_dir("build/waveform-cpu")
print(result["model_part_bits"])
~~~

To use a different generator with the same settings, add
`--set data.generator=chaotic` and give that run a separate output path.
For a selection of supported sources and options, see the
[generator catalog](../../doc/source/generators.rst).
The requential and V-information examples use [their own configurations](../../experiments/demos/);
their budgets and window lengths are not identical to this quickstart.

## Reproduce the examples and checks

Install the development extras and start in the repository root:

~~~sh
python -m pip install -e '.[dev]'
python publications/technical_report/reproduce.py
~~~

The script creates a new directory under `build/report_demo/` and prints its
path. To choose the directory explicitly, pass `--run-root PATH` with a path
that does not yet exist. This avoids reusing a training run when reproducing
the report. The report's checked-in evidence and figure are left intact.
The output includes the three example runs, a JSON summary with versions and
configuration hashes, an updated figure, and the local test output. Use
`--skip-checks` to skip the test suite while running the examples and plotting.

In the original archived evidence, the CPU runtime was Windows with Python
3.12.13, PyTorch 2.8.0+cpu, NumPy 2.2.6, and Pydantic 2.12.3. The
[Windows CPU requirements](requirements-win-cpu.txt) pin those dependencies
and support packages. To reproduce that environment in PowerShell:

~~~powershell
uv venv --python 3.12.13 .venv-report
uv pip sync --python .venv-report/Scripts/python.exe --torch-backend cpu publications/technical_report/requirements-win-cpu.txt
uv pip install --python .venv-report/Scripts/python.exe --no-deps -e .
.venv-report/Scripts/python.exe publications/technical_report/reproduce.py
~~~

The numerical values describe the archived run; fresh arithmetic and model
runs may differ across runtimes. The tests in `reproduce.py` run without
the GIFT-Eval dataset and the published Moirai weights. For those integration
tests, use Linux with `GIFT_EVAL_DIR` set to the [GIFT-Eval snapshot][gift]
and `MOIRAI_SMALL_DIR` set to a directory containing the
[Moirai-Small weights][moirai], then run `python -m pytest tests/episynth -q -rs`.

| Evidence | Files or steps |
| --- | --- |
| Prequential replay | `window_loss.f32` and the final `heldout_ema_1.f32` (or its raw counterpart), plus metadata for checking counts |
| Predictive V-information replay | `v_information.json` and paired `test_unconditional.f32` and `test_conditional.f32` |
| Requential direct audit | Per-step costs and aggregate fields in `estimator_result.json`; these are estimates rather than payload bits |
| ORC decoder replay | `indices.bin` and the shared inputs, seeds and settings described in the [ORC decoding example](../../doc/source/measurements.rst#L154-L191) |
| Published values and checks | [example results](data/example_results.json), [recorded test results](data/test_results.json), and [pytest output](data/pytest_output.txt) |

[gift]: https://huggingface.co/datasets/Salesforce/GiftEval
[moirai]: https://huggingface.co/Salesforce/moirai-1.1-R-small

## Use already prepared observations

The library's `Corpus` command stores the output of a registered generator.
For existing observations, the [observed rows example](examples/observed_rows.py)
shows a separate Python adapter. Prepare two `.npy` arrays of finite univariate
rows with the same length (at least 12), split by original series or by
non-overlapping raw time intervals before forming rows:

~~~sh
python publications/technical_report/examples/observed_rows.py \
    --train train.npy --heldout heldout.npy --out build/observed-rows
~~~

The script makes one seeded training or held-out forecast window per row,
predicts four points from eight, and recomputes the prequential estimate
from the saved losses. It records the two input hashes. The script cannot
verify that differently named files were split from disjoint raw data; the
caller supplies that split and handles missing data and time alignment.

The adapter was verified on two non-overlapping periods from the
[annual sunspot observations](https://www.statsmodels.org/stable/datasets/generated/sunspots.html):
1700–1827 (eight 16-year training rows) and 1945–2008 (four held-out rows).
The observations are not bundled with the example.

## Evaluate a checkpoint on GIFT-Eval

After the Waveform quickstart, with the external benchmark snapshot available:

~~~sh
python -m episynth.evaluation.run --data "$GIFT_EVAL_DIR" --model moirai \
    --checkpoint build/waveform-cpu/ckpt_1.pt --weights ema \
    --patch-size 8 --context-max 32 --horizon-max 64 --device cpu \
    --configs m4_hourly --out build/eval-m4-hourly
~~~

The evaluator writes one configuration row to `build/eval-m4-hourly/summary.csv`.
The checkpoint accepts eight-point patches and at most 16 tokens. This
command uses four context tokens and at most eight forecast tokens, enough
for M4 hourly's 48-point forecast horizon. The optional evaluation command
scores a fitted model on real series; it does not estimate epiplexity on
the benchmark data. The manuscript [Can Epiplexity Guide Synthetic Data
Selection for Time Series Forecasting?](../cpal2027/main.pdf), submitted to
CPAL 2027, reports the larger forecasting experiment.

## Build the report PDF

With pdfLaTeX and BibTeX, run `python build_report.py` from this directory.
The build uses the checked-in [Waveform figure](figures/waveform_quickstart.pdf),
checks the eight-page limit, cross-references and overflow, and records PDF
and source hashes in [data/build_verification.json](data/build_verification.json).
With the library and Matplotlib installed, `python make_plots.py` regenerates
the figure from the archived example JSON; `--results` and `--out` select
fresh evidence and a separate output directory.
