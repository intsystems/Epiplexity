# episynth: A Python Library for Epiplexity Estimation and Synthetic Time Series Generation

[Read the report](main.pdf) · [LaTeX source](main.tex) · [Companion analysis](../article/README.md) · [Current manuscript](../cpal2027/README.md)

Can a learning curve help choose a synthetic generator for forecast pretraining?
Sections 1–2 introduce epiplexity and work through the prequential estimate
on 256 Waveform windows. Section 3 shows how predictive V-information
measures the gain from seeing the past and how requential coding measures
the cost of teaching a student. Section 4 compares all three measurements
with real forecasting performance across eleven generators.

Section 5 introduces the implemented generators and shows how to run
the example on Chaotic (Lorenz and Mackey–Glass trajectories).
Sections 6–8 cover matched training runs, the Ornstein–Uhlenbeck likelihood
reference, validation, and how to evaluate a generator of your own.
The [meeting notebook] runs all three estimators on CPU and includes the archived CRPS comparisons.

[meeting notebook]: ../../experiments/demos/demo_estimators.ipynb

## Build the PDF

With pdfLaTeX and BibTeX installed, run from this directory:

```console
python build_report.py
```

The build reads the committed figures and test counts. It checks the
eight-page budget, cross-references, and text overflow, and records source
and PDF hashes in [data/build_verification.json](data/build_verification.json).
Source hashes use LF line endings so that LF and CRLF checkouts agree.
The report shares the prequential transfer figure and the cross-method
correlation table with the earlier research article.

## Reproduce the measurements and validation

The published CPU examples used 64-bit Windows, Python 3.12.13, and PyTorch 2.8.0+cpu.
The project’s development lock currently selects a different PyTorch version.
The [Windows CPU requirements] pin the report dependencies and their transitive versions for a fresh installation.
The original run recorded only a subset of the installed versions in [data/example_results.json](data/example_results.json).

From the repository root in PowerShell, with Python 3.12.13 and uv installed:

```powershell
uv venv --python 3.12.13 .venv-report
uv pip sync --python .venv-report/Scripts/python.exe --torch-backend cpu publications/technical_report/requirements-win-cpu.txt
uv pip install --python .venv-report/Scripts/python.exe --no-deps -e .
.venv-report/Scripts/python.exe publications/technical_report/reproduce.py
```

[Windows CPU requirements]: requirements-win-cpu.txt
[GIFT-Eval]: https://huggingface.co/datasets/Salesforce/GiftEval
[Moirai-Small]: https://huggingface.co/Salesforce/moirai-1.1-R-small

The [example runner](run_examples.py) uses the [prequential](examples/prequential.json),
[requential](../../experiments/demos/requential.json), and
[V-information](../../experiments/demos/v_information.json) configurations.
It checks the prequential decomposition and paired test loss difference from
saved vectors, requential KL and overhead totals from per-step records, and
the OU reference at two quadrature resolutions. The CPU run directories are
under `build/report_demo`.

The reproduction script runs the CPU suite with both external asset variables cleared, then regenerates the three report figures.
Use `--skip-checks` to keep the recorded test outcomes while refreshing examples and figures.
The published Windows run had 334 passes and five skips.
Three checks require POSIX file locking, one requires the GIFT-Eval snapshot, and one requires Moirai-Small weights.

For the full suite, use Linux with the development environment installed.
The integration checks read `m4_hourly` and `bizitobs_l2c/H` from [GIFT-Eval] and `model.safetensors` from [Moirai-Small].

```bash
export GIFT_EVAL_DIR=/path/to/GiftEval
export MOIRAI_SMALL_DIR=/path/to/Moirai-Small  # contains model.safetensors
uv run --no-sync pytest tests/episynth -q -rs
```

## Evaluate the demo checkpoint on CPU

After the prequential example finishes, run the following from the repository root with the GIFT-Eval snapshot available:

```bash
python -m episynth.evaluation.run --data "$GIFT_EVAL_DIR" --model moirai \
    --checkpoint build/report_demo/prequential/ckpt_1.pt --weights ema \
    --patch-size 8 --context-max 32 --horizon-max 64 --device cpu \
    --configs m4_hourly --out build/report_demo/eval_m4_hourly
```

The evaluator writes one configuration row to `build/report_demo/eval_m4_hourly/summary.csv`.
This checkpoint accepts eight-point patches and at most 16 tokens.
The command uses four context tokens and eight forecast tokens, enough to score the 48-point M4 hourly horizon.

| Artifact | Evidence |
| --- | --- |
| [data/example_results.json](data/example_results.json) | Numerical example results, configuration hashes, and environment |
| [data/test_results.json](data/test_results.json), [data/pytest_output.txt](data/pytest_output.txt) | Per-test outcomes and skip reasons |
| [data/check_summary.tex](data/check_summary.tex) | Component counts used in the validation table |
| [figures/architecture.pdf](figures/architecture.pdf) | CPU and archived Waveform series with their selected forecast windows |
| [figures/execution.pdf](figures/execution.pdf) | Pre-update training losses and final checkpoint evaluation |
| [figures/demo_loss.pdf](figures/demo_loss.pdf) | Learning curves and cumulative excess loss for the CPU and archived runs |
| [Shared transfer figure](../article/figures/transfer_results.pdf) | Geometric-mean CRPS ratios for eleven generators at both budgets |
| [Shared coding table](../article/data/coding_correlation_table.tex) | Full-set rank associations with archived CRPS for all three measurements |

The archived Waveform panels use the committed configuration, batch means,
and held-out EMA score in the [run directory](../../experiments/episynth/series2_2026-10-19/runs/s2_waveform/).
The [run archive](../../experiments/episynth/README.md) describes the
separately distributed loss vectors and checkpoints. The
[article analysis](../article/analyze_runs.py) reconstructs linear areas
from the committed batch means.

The [measurement guide](../../doc/source/measurements.rst) documents the
entry points, result fields, and units. The
[extension guide](../../doc/source/extending.rst) describes how to load an
external estimator in the same process as the training CLI.
