CPU quickstart
==============

Train a small Moirai model on Waveform series and recompute the
prequential estimate of epiplexity from its saved losses. This example
uses only generated data and starts from randomly initialized weights.

Train the forecaster
--------------------

After :doc:`installing episynth <installation>`, save
:download:`prequential.json <../../publications/technical_report/examples/prequential.json>`
in your working directory. From a repository checkout, the same file is
``publications/technical_report/examples/prequential.json``.

.. code-block:: bash

   python -m episynth.train --config prequential.json --out build/waveform-cpu

The configuration uses 256 training windows and 128 separate held-out
windows on CPU. Each window contains a history and a 16-point forecast
target. The trainer records the loss on every training window before its
batch update, and the final predictor's loss on the held-out windows.
Use a fresh ``--out`` directory for a new run.

Read the estimates
------------------

.. code-block:: python

   from episynth.estimators.prequential import PrequentialEstimator

   result = PrequentialEstimator(variant="ema").from_run_dir("build/waveform-cpu")
   print(int(result["n_windows"]))
   print(result["model_part_bits"])

The first line reports ``256``. The second reports the prequential excess:
the training losses minus the loss expected if the final predictor had
been used throughout training. It is an estimate in bits for this
training run. The call reads ``window_loss.f32`` and
``heldout_ema_1.f32`` without retraining.

See :doc:`measurements` for the formula, other measurements, and what the
saved files contain. To repeat the run with a different source, pick a
generator in :doc:`generators` or prepare rows using the
:ref:`Python adapter <using-your-own-series>`.
