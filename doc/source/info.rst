.. _abstract:

About episynth
==============

``episynth`` supports experiments that compare time-series generators or
learning procedures under common forecasting settings. A generator or a
Python adapter supplies series, and a window defines the history available
to the forecaster and the future it predicts. Forecast quality on held-out
series can be measured separately from the training run.

.. _measurement-methods:

Measurements
------------

Prequential and requential coding estimate different description costs for
a specified learning procedure. Predictive V-information measures how
much access to the history improves a forecast for the chosen family of
predictors. See :doc:`measurements` for the data, units, and saved results
of each method.

.. _try-the-generator-on-cpu:

Try episynth
------------

The :doc:`quickstart` fits a small model on generated series. To work with
prepared observations, see :ref:`using-your-own-series`.

.. _publications:

Technical report and study
--------------------------

The :doc:`technical-report` covers the library interfaces, worked examples,
and checks. The :doc:`experiments` page explains how we used the library to
compare synthetic pretraining data for forecasting real time series.

.. _repository-layout:
.. _development:
.. _documentation:

Source and contributors
-----------------------

The `GitHub repository <https://github.com/intsystems/episynth>`_ contains
the MIT-licensed library. Danila Chernousov, Mark Ikonnikov, Daniil Kazachkov,
and Alexey Kravatskiy developed episynth at the Moscow Institute of Physics
and Technology. See :doc:`contributing` for the checkout, tests, and docs
build.
