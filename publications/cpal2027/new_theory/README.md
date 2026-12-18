# Counterexamples for conditional epiplexity in time-series forecasting

## Contents

* short.tex builds the four-page theorem, proof and fixed-precision check.
* main.tex builds the 16-page research note. Pages 11 and 12 show the
  learning curves, page 13 proves the endpoint law and plots the independent
  follow-up, and page 16 compares the two scores in the eleven-generator
  archive. All sources are in English. The existing manuscript is unchanged.
* To include just the main graphic in a paper, copy cpal_figure.tex
  and figures/training_shift.pdf, preserving the figures/ directory.
  Load graphicx and use \input{cpal_figure}. The caption assumes that
  the shift example has been defined. Other plots are in figures/ as
  vector PDFs and high-resolution PNGs.
* The standalone three-page proof is cpal_insert.tex. It requires
  amsmath, amssymb, amsthm and a theorem environment. Use the proof even
  without the random-walk construction. Its page breaks only apply in the
  supplied wrapper. shift_check.tex adds the experimental page.

## Mathematical checks

For the optional algebra checks, run 'python verify.py'
after the CSVs are available. This verifies the quadratic identities for all
four pairs of signs, the full moment drift, the triangular system, the
second-order KL expansion, the fourfold increments, and the integral
in the limit for factorized forecasts. It also checks the paired contrasts,
the frequencies of negative area and the published rank correlation.

## Quick reproduction

Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0 were used. All simulations run on
CPU. The small benchmark table is included with its source link below.
No external downloads, trained models or GPU are needed for simulation.
For the full simulation and LaTeX build run the following in a fresh copy.

    python -m pip install -r requirements.txt
    bash reproduce.sh

To rerun numerical checks without LaTeX use 'bash reproduce.sh data'.
This replaces results/ and figures/ outputs. Rebuild only the plots and
LaTeX tables from the supplied CSVs with 'bash reproduce.sh figures'. To build both PDFs from the existing
tables without rerunning simulations use 'bash reproduce.sh pdf'. The build
requires pdflatex with standard LaTeX packages including lmodern, microtype,
titlesec and pgfplots 1.18. Files main.pdf and short.pdf are the outputs.

## Files and interpretation

* shift.py generates shift.csv using 4096 independent paths and verifies
  the bit law exhaustively at precisions 1 through 10. Copied bits cancel
  exactly. The matched-fit information gain is deterministic. The coupled
  prefixes across sample sizes permit paired standard errors.
* coding.py generates coding.csv. The diagonal rows use h=N. Fixed-horizon
  rows use h=64. Each setting uses 1024 paths. Move counts are sufficient
  for both likelihood ratios and updates, so each window needs just a
  binomial draw. The optional resets try a student copy and at most eight
  recovery windows at powers of two. Unsuccessful attempts roll back.
* scenery.py generates scenery.csv by independent path simulation and by
  finite analytic bounds. The product score uses an unbiased random-lead
  estimator. The spatial truncation in the numerical bounds is chosen
  conservatively, with floating-point rounding still present.
* checks.py generates enumeration.csv, raw_control.csv and finite.csv.
  These contain the tiny-horizon exhaustive checks, direct uncentered
  area check, and finite-size quadratic reference curves, respectively.
* learning.py uses the same streams and sample order as shift.py and the
  fixed-horizon checks in coding.py. It replays 162 reported statistics over
  15 archived checkpoints. In a separate control at b=17, schedules share
  real bits and uniforms, while student samples may differ. The h=64 runs
  have separate seeds by schedule. The four traces use 60 checkpoints each
  with 49 plotted from N=16 onward on logarithmic axes. All risks are
  population excess risks, evaluated after each recorded update. No extra
  test sample is required because the data law is known.
* endpoint.py tests the new endpoint limit on a fresh stream. It computes
  the raw area directly from signs, using 8192 independent trajectories up
  to N=262144. The earlier coupled control uses 4096 trajectories up to
  N=65536. The follow-up reports pointwise Wilson intervals at 95 percent.
* archive.py reads the two short-run columns in source/rows.tex. Ratios
  are descriptive, since the archive uses different models and protocols.
* figures.py builds four figures from the recorded statistics.
* tables.py regenerates typeset tables and plot data from the CSVs.
  Seeds appear in the corresponding scripts. No simulation uses a GPU.

Scores are in nats. The suffix _se indicates a Monte Carlo standard error,
_scaled denotes division by the square root of the corresponding size,
and _slope refers to paired differences divided by the increase in log N
or sqrt(N), as appropriate. In coding.csv pre is the control-variate area
and pre_risk uses conditional mean excess risk at each step. The raw area
has the same expectation and can have much higher variance. In shift.csv
the true surprisal is constant, so pre equals the raw area. The last-column
information gain is per window. It is not multiplied by the dataset size.
The experiments address the models in the note, with a population endpoint.
They do not estimate the shortest program or rerun the eleven-generator
Moirai experiments. The independent analytic bound on its optimal length
is the content of Lemma 1 under the stated runtime assumption.

## Manuscript reference

https://github.com/intsystems/Epiplexity/tree/11bf4938ea70be029cb94db65a5db92c64336a46/publications/cpal2027

The excerpt source/rows.tex is from the paper's published table at
https://github.com/intsystems/Epiplexity/blob/11bf4938ea70be029cb94db65a5db92c64336a46/publications/cpal2027/data/rows.tex
