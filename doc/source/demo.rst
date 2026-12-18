.. _cpu-demonstration-and-generated-api:

Examples
========

Choose an example by the experiment you want to run:

.. list-table::
   :header-rows: 1

   * - Example
     - What you get
   * - :doc:`CPU quickstart <quickstart>`
     - A prequential estimate from a Waveform training run, recomputed from
       two saved loss files.
   * - :ref:`The CPU notebook <cpu-notebook>`
     - Side-by-side examples of prequential coding, predictive V-information,
       and a requential run whose encoded student can be replayed.
   * - :ref:`Your own prepared observations <using-your-own-series>`
     - A prequential estimate from separate training and held-out arrays.
   * - :doc:`Research study <experiments>`
     - The archived synthetic pretraining comparison on real forecasts,
       with links to the saved analyses.

.. _cpu-notebook:

CPU notebook
------------

:download:`Download the notebook <../../experiments/demos/demo_estimators.ipynb>`.
The notebook includes figures from the archived comparison. From a
repository checkout with the development dependencies installed
(see :doc:`contributing`), open it with:

.. code-block:: bash

   uv run --no-sync jupyter lab experiments/demos/demo_estimators.ipynb

For a non-interactive run from the repository root:

.. code-block:: bash

   OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
     uv run --no-sync jupyter nbconvert --to notebook --execute \
     --ExecutePreprocessor.timeout=300 \
     --output demo_estimators.executed.ipynb --output-dir /tmp/episynth-demo \
     experiments/demos/demo_estimators.ipynb

The executed copy goes in ``/tmp/episynth-demo``. The notebook writes the
small runs under its ``runs/`` directory. For a fresh fit, move the previous
demo run directories aside before opening the notebook again.

.. _automatically-generated-documentation:

Python interfaces
-----------------

See the :doc:`estimator API <api/estimators>` for keyword arguments and
return values. In Python, ``episynth.estimators.available()`` lists the
registered names, and ``build("prequential")`` constructs the default
prequential estimator.
