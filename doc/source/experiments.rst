.. _experiment-workflow:

Research study
==============

`Can Epiplexity Guide Synthetic Data Selection for Time Series Forecasting?
<https://github.com/intsystems/episynth/blob/main/publications/cpal2027/main.pdf>`_,
submitted to CPAL 2027, asks whether measurements on synthetic time series
can help choose data for pretraining a forecaster. We trained separate
Moirai-Small models on the generators at matching training-window counts
and tested the resulting forecasts on GIFT-Eval, a benchmark of observed
series, without fine-tuning.

.. _research-question:

What the comparison found
-------------------------

In the original comparison, the prequential and requential estimates of
epiplexity and predictive V-information were weakly associated with
forecast accuracy. The original requential comparison used only the
smaller teacher-training budget. At the larger budget, selecting by
forecast accuracy on other real dataset families worked better than
matching synthetic windows to observations available before forecasting.

.. _saved-series:

Reproduce the reported comparisons
----------------------------------

The `analysis instructions <https://github.com/intsystems/episynth/blob/main/publications/cpal2027/README.md#reproduce-the-figures-and-tables>`_
rebuild the figures and tables from checked-in summaries, without retraining
or downloading model weights. The
`experiment archive <https://github.com/intsystems/episynth/blob/main/experiments/episynth/README.md>`_
lists the original run configurations, loss curves, forecast summaries,
and where to find larger artifacts.

Pipeline
--------

A full rerun uses the archived seeds, generator settings, forecasting
windows, model and optimizer settings. It also needs the specified data
corpora or generators, a local GIFT-Eval snapshot, and resources to train
the models. The :doc:`quickstart` exercises a small version of training
and loss replay on CPU. The :doc:`measurements` guide describes each method's
input splits and outputs.

ARIMA coefficient sampling
--------------------------

The archived experiments used the legacy ARIMA coefficient mode.
See :ref:`arima-mode` before comparing with a new run.

Undefined evaluation metrics
----------------------------

Forecast summaries report ``NaN`` when a metric is undefined, such as a
scaled error for a constant history or a score with no eligible targets.
Use the reported counts to check what entered the calculation. Rank
correlations are undefined when the input is constant or too small.

Reproducibility and scope
-------------------------

The reported comparisons concern the tested generators, forecasting model,
and forecast horizons. To compare new runs, hold the window rules, seed
splits, initialization, training settings, and scoring procedure fixed
except for the quantity you intend to change. The small CPU checks do not
rerun the full study.
