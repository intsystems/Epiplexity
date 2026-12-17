# Can Epiplexity Guide Synthetic Data Selection for Time Series Forecasting?

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Appendices](details.tex) · [Document history](../README.md)

We compare eleven synthetic generators for pretraining forecasters on real time-series
tasks without fine-tuning. At fixed numbers of training windows, prequential and
requential estimates of epiplexity and predictive V-information correlate weakly with
forecast accuracy on GIFT-Eval. Similarity to observations available before forecasting
tracks accuracy more closely within individual tasks, but choosing by forecast accuracy
on other dataset families produces better forecasts than choosing by similarity.
The paper gives a binary example where both estimates of epiplexity diverge and a
separate example where the three measures agree while forecast losses differ.

## Build the paper

From `publications/cpal2027/`, with pdfLaTeX, BibTeX, latexmk, TeX Gyre Pagella
and Helvetica installed:

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
```

The checked-in figures and table rows suffice to compile. The compiled
output is `build/main.pdf`. The version at [main.pdf](main.pdf) is the current
public manuscript. The [v9 tag](https://github.com/intsystems/Epiplexity/tree/cpal2027-v9/publications/cpal2027)
preserves the earlier version.

## Reproduce the figures and tables

These checks use the [published shared summaries](../article/data/), the
[catch22 comparison](../article/feature_space/data/), and the
[lagged Gaussian simulations](../article/temporal_identifiability/data/).
No new training, model downloads or GPU are required.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/check_theory.py
.venv/bin/python analysis/results.py
.venv/bin/python analysis/figures.py
.venv/bin/python analysis/selection.py
.venv/bin/python analysis/similarity_method.py
.venv/bin/python analysis/downstream_figure.py
```

- [check_theory.py](analysis/check_theory.py) checks identities and bounds
  numerically; the arguments are in the paper.
- [results.py](analysis/results.py) and [figures.py](analysis/figures.py)
  regenerate the comparison from 2M to 40M training windows.
- [selection.py](analysis/selection.py) reproduces the selection and similarity
  tables, lag checks and appendix selection figure from saved summaries.
  The task-to-family map is extracted directly from the published comparison.
- [similarity_method.py](analysis/similarity_method.py) checks and redraws the
  fifth-neighbor example from [the saved input](data/method-example.json).
  The M4 Monthly observations are a segment of the published
  [GIFT-Eval examples](../article/data/gift_eval_examples.json); no forecast
  outcomes were used for this illustration.
- [downstream_figure.py](analysis/downstream_figure.py) pairs each estimate
  with forecast scores at the same generator, budget and seed and aggregates
  relative CRPS over the 55 tasks. Requential KL is available at 2M only.
  The second Waveform initialization is a sensitivity check, not a seed sweep.

Run `.venv/bin/python analysis/verify.py` to check the 22 primary runs and
1,210 task evaluations against the [saved experiment outputs](../../experiments/episynth/).
The optional [Figure 1 input replay](analysis/recompute_similarity_example.py)
requires `pycatch22==1.0.2` and the [pinned generator checkout](https://github.com/intsystems/Epiplexity/tree/009ccdbb566b8885c865c524abf56d1be0247412).
