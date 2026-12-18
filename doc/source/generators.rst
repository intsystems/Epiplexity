.. _choosing-a-synthetic-generator:

Generators
==========

A generator produces a fixed-length, univariate series for each seed.
Choose ``data.generator`` in a training configuration or call a generator
class directly in Python. For a fixed configuration, a seed identifies
the same series regardless of the other seeds in the batch.

Available generators
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Configuration name
     - What it generates
   * - ``waveform``
     - Sums of sawtooth, square, or triangular waves.
   * - ``timesynth``
     - Combinations of periodic and autoregressive signals with noise.
   * - ``tsi``
     - Additive or multiplicative combinations of trend, seasonality, and noise.
   * - ``ets``
     - Series with exponential-smoothing dynamics for level, trend, and seasonality.
   * - ``stepfunction``
     - Flat segments joined by jumps, ramps, or sigmoids.
   * - ``arima``
     - Autoregressive and moving-average series with optional differencing.
   * - ``garch``
     - Returns with changing volatility, or cumulative sums of those returns.
   * - ``fbm``
     - Fractional Brownian motion or its increments.
   * - ``kernelsynth``
     - Gaussian-process draws from combinations of kernels, with optional trend.
   * - ``sde``
     - Mean-reverting trajectories with randomly switching regimes.
   * - ``chaotic``
     - A coordinate of a Lorenz trajectory or a scalar Mackey–Glass trajectory.
   * - ``ou``
     - A discrete Ornstein–Uhlenbeck process with a known prior on its
       autoregressive coefficient, used for Bayesian likelihood checks.

Each seed yields one fixed-length series. ``WindowSpec`` determines how much
of its history the model receives and how far ahead it forecasts. The same
interface can read a saved ``Corpus`` or sample from a ``Mixture`` of sources.
See :doc:`api/generators` for constructor options.

Save and reuse generated series
-------------------------------

A ``Corpus`` stores rows from a registered generator with its settings and
seed range. To save a small Waveform corpus:

.. code-block:: bash

   python -m episynth.corpus --generator waveform --first-seed 0 --n 8 --length 64 --workers 1 --out build/waveform-bank

.. code-block:: python

   from episynth.corpus import Corpus

   rows = Corpus("build/waveform-bank").generate([0, 1])
   print(rows.shape)  # (2, 64)

A training corpus must cover every seed used by the run, including its
held-out splits. To use prepared observations instead of generating rows,
use the :ref:`Python adapter <using-your-own-series>`.

.. _arima-mode:

ARIMA coefficient modes
-----------------------

The default ``coefficient_mode="legacy"`` preserves the archived experiments:
a root-order error rejects the candidate coefficient vectors, so that
mode uses a small uniform fallback. Set ``coefficient_mode="corrected"``
explicitly for new runs that should sample coefficients using the
intended lag polynomial. The two settings generate different data.

For online generation, set ``data.generator_args.coefficient_mode`` in the
configuration. When generating a corpus, pass
``{"coefficient_mode": "corrected"}`` as ``generator_args`` to ``generate_corpus``.
Corpus manifests record the mode and require matching settings across parts.

.. _chaotic-generator:

Chaotic as a forecasting test case
----------------------------------

For each seed, Chaotic chooses either Lorenz or Mackey–Glass and draws the
parameters, integration step, and starting state or history. Lorenz uses
fourth-order Runge–Kutta and exposes one of its three coordinates.
Mackey–Glass uses forward Euler and depends on a delayed value.
Both discard the first 2,000 steps. The trajectories have no added observation
noise. If the returned series contains nonfinite values, the generator
replaces it with Gaussian noise.

The forecaster sees only the sampled values. It has to infer the hidden
state from a short history, and small errors in that state can grow over
time. This makes Chaotic a test of how much of the short-term dynamics the
model can use. To compare it with another source, keep the forecaster,
window specification, and training budget fixed.

From the repository root, run the prequential CPU example on Chaotic:

.. code-block:: console

   python -m episynth.train --config publications/technical_report/examples/prequential.json --set data.generator=chaotic --out build/report_demo/chaotic

The generator choice is independent of the measurement. See
:doc:`measurements` for the prequential and requential estimates of
epiplexity and predictive V-information.

Numerical checks for Chaotic
----------------------------

The tests use fixed parameters and short trajectories. For Lorenz, they
compare fourth-order Runge–Kutta against a high-accuracy SciPy DOP853
solution. Halving the step reduced the maximum absolute error by factors
of 14.6 to 19.6 across the test trajectories, close to the fourth-order
factor of 16.

For Mackey–Glass, constant initial history gives an analytical solution
over the first delay interval. Halving the forward Euler step roughly
halved the error. A separate scalar calculation checks that after the
delay the implementation uses previously computed values at the right
step, including in a batch with different delay lengths.

Run the numerical checks with:

.. code-block:: console

   python -m pytest tests/episynth/test_chaotic.py -q
