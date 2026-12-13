# Epiplexity and the Predictive Value of Synthetic Time Series

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Appendices](details.tex) · [Document history](../README.md)

We study how much of the structure acquired during synthetic pretraining
improves forecasts on a new series. The paper derives conditions for optimal
transfer and compares the effects of longer training across generators,
datasets and sampling frequencies.

## Build the paper

Run the following command in `publications/cpal2027/` with latexmk, pdfLaTeX
and BibTeX installed. The committed figures and table are sufficient.

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
```

The output is `build/main.pdf`. The reviewed PDF at [main.pdf](main.pdf)
stays in place during local builds. For a fixed snapshot of the whole
repository, check out the tag `cpal2027-v9` in a fresh clone.

## Reproduce the analysis

The scripts read the [shared tables](../article/data/) and
[experiment logs](../../experiments/episynth/). The comparison uses
initialization zero at both budgets for eleven generators. The archived
identifier `sde` denotes the [regime-switching Ornstein–Uhlenbeck process](../../src/episynth/generators/sde.py).
No training, model downloads or GPU are required.

From this directory, use Python 3.12 in a separate environment. Matplotlib
uses Lato when available and falls back to DejaVu Sans.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/verify.py
.venv/bin/python analysis/check_theory.py
.venv/bin/python analysis/results.py
.venv/bin/python analysis/figures.py
```

- [verify.py](analysis/verify.py) reconstructs the areas, held-out losses,
  log losses and CRPS ratios from 22 runs and 55 GIFT-Eval tasks.
- [check_theory.py](analysis/check_theory.py) checks the area identity,
  bounds over permutations, transfer inequality and supplementary results
  numerically. The proofs are in the manuscript.
- [results.py](analysis/results.py) writes [the rows of Table 1](data/rows.tex)
  and four CSV files under `build/results/`. The files `generators.csv` and
  `associations.csv` give the measurements for Tables 1 and 2.
  The files `tasks.csv` and `frequencies.csv` give the gains for each task
  and comparisons across sampling frequencies.
- [figures.py](analysis/figures.py) reads those CSVs and regenerates
  [Figure 1](figures/progress.pdf) and [Figure 2](figures/frequencies.pdf).
