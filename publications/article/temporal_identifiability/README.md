# Temporal identifiability and prequential area

[Read the six-page PDF](supplement.pdf) · [Main article](../main.pdf) · [Simulation summary](data/summary.json)

The supplement addresses two questions about a forecasting learner. Can its
entire prequential area curve determine which lag dependence it learned? When
does the description cost of the selected mechanisms order target performance?

| Pages | Results | Source |
| --- | --- | --- |
| 1–2 | Theorems S1 and S2. A sign symmetry preserves every pre-update loss. A likelihood ratio gives exact minimax selection error and excess CRPS as functions of target history length. | [theory.tex](theory.tex) |
| 3–4 | Coupled training paths, a broken-symmetry control, identification from ordered histories, next-step scores and the Moirai archive | [experiments.tex](experiments.tex) |
| 5 | Main Theorem 1. Endpoint correction, a discrete Markov example with adjustable area exponent, and an E3B comparison | [article_theorems.tex](article_theorems.tex) |
| 6 | Main Theorem 2. Optimality under alignment, a sharp bound for approximate alignment, and exhaustive selection for six mechanisms | [article_theorems.tex](article_theorems.tex) |

The Gaussian example is a controlled conditional shift. The mechanism
experiment uses covariate shift and a prescribed code. Both calculation and
simulation use the same forecasting task within each experiment. The Moirai
comparison is descriptive. The archive alone cannot establish the symmetry
assumption, the common ordering of mechanisms or a neural learning exponent.

## Reproduce on CPU

From this directory in a checkout of the repository, use Python 3.10 or
newer with the [article dependencies](../requirements.txt) and pdfLaTeX.

```console
python -m pip install -r ../requirements.txt
python experiment.py
python article_checks.py
python render.py
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
```

Alternatively, run `python reproduce.py` and `python build_report.py` from
the parent directory to rebuild the article and supplement together. The
committed tables and plot also allow PDF compilation without simulation.

All simulations use NumPy's default generator with root seed 771321. The pilot
retains its original draw order. Separate streams index the additional settings,
replicates, target signs and main-theorem checks. The scripts require no
checkpoints, GPU, downloaded benchmark data or notebook execution.

## Data and checks

| File under [data](data/) | Observations and interpretation |
| --- | --- |
| [pilot.csv](data/pilot.csv) | All 33 pair counts for the same 250,000 trials. Exact pointwise and Bonferroni-adjusted binomial intervals and paired CRPS standard errors. |
| [paired_paths.csv](data/paired_paths.csv) | One row per pair of training paths, with maxima over 131,072 prefixes and a common positive ridge prior as the negative control. |
| [histories.csv](data/histories.csv) | Sign-specific results from one million ordered histories with a fresh evaluation pair. Prefixes of a history are reused. |
| [next_step.csv](data/next_step.csv) | Next-observation excess CRPS conditional on the fitted slopes. Equal allocation across fits. Standard errors use within-fit variance. |
| [sparse_updates.csv](data/sparse_updates.csv) | Expectations from binomial masses and simulated log losses over 16,384 independent streams at eight nested budgets. |
| [mechanisms.csv](data/mechanisms.csv) | Target scores for the seven ordered prefixes and one reversal. Mask positions index features 1 through 6 from left to right. All subsets share the same target windows. |
| [ou_endpoints.csv](data/ou_endpoints.csv) | Three recorded OU training streams, each evaluated with three endpoints at the same budget. |
| [summary.json](data/summary.json) | Pilot, replication and exploratory source and transfer statistics. |

[experiment.py](experiment.py) checks the beta probabilities against Student
tails and uses the realized Gaussian CRPS on each outcome. Its broad numerical
guards detect simulation errors and are separate from the reported intervals.
It reads the primary runs with initialization seed zero from
[run_statistics.csv](../data/run_statistics.csv),
[checkpoint_statistics.csv](../data/checkpoint_statistics.csv) and
[task_ratios.csv](../data/task_ratios.csv). The 3,025 pair comparisons share
generators and tasks.

[article_checks.py](article_checks.py) checks the population objective on
all 64 six-feature subsets and the transfer bound on every applicable pair.
It also verifies the embedded archive hash in the
[executed E3B notebook](../../../experiments/demos/E3B_replication_and_E2_pilot.ipynb)
and reads only the continuous, width-256, flat-schedule traces and endpoints.
[render.py](render.py) turns the result tables into the three LaTeX tables and
the [vector figure](data/identification.pdf).
