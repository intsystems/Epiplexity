.. _architecture:

Architecture
============

An experiment combines a source of series, a forecasting window, and a
model. An estimator runs its own training and measurement procedure on
those inputs. The evaluation package can then test a fitted model on
held-out series. Start with the :doc:`quickstart` to see these pieces in a
small run.

Layers
------

The data, model, training, and evaluation layers provide reusable
components. Each estimator assembles the components its protocol needs.

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Module
     - Purpose
   * - ``episynth.generators``
     - Eleven univariate generator families, including Waveform, KernelSynth,
       and :ref:`Chaotic <chaotic-generator>`, plus the OU reference source.
       For a fixed generator configuration, ``generate(seeds)`` returns
       one series of length ``L`` per seed in an array of shape ``(n, L)``.
   * - ``episynth.windows``
     - Forecasting windows. ``WindowSpec`` defines the task shape, ``WindowBatch`` holds
       a batch of windows, and ``WindowStream`` streams batches in ascending seed order
       on a background thread.
   * - ``episynth.model.moirai``
     - Moirai 1.x port with ``MoiraiModule``, ``MoiraiConfig``, ``Mixture`` (a mixture
       distribution with ``log_prob`` and ``sample``), and support for loading compatible
       Moirai 1.x checkpoints.
   * - ``episynth.training``
     - Shared ``Trainer`` for window batches, EMA weights, checkpointing, resuming runs,
       and held-out evaluation. Override ``compute_loss`` for a protocol-specific step.
   * - ``episynth.evaluation``
     - Forecasters, metrics, and the ``run`` entry point for GIFT-Eval evaluation.
   * - ``episynth.estimators``
     - Registry for the two epiplexity estimators, predictive V-information, and custom methods.

Estimator plugin interface
--------------------------

The :class:`episynth.estimators.base.EpiplexityEstimator` protocol takes
an initialized model, a generator, a window specification, a training
configuration, and an output path. Its return values are specific to
the measurement. See :doc:`extending` for a registered Python example.

Built-in estimators
-------------------

* :class:`episynth.estimators.prequential.PrequentialEstimator` sums the
  pre-update window losses and subtracts the cost of scoring the same
  number of windows at the final model's held-out loss rate.
* :class:`episynth.estimators.requential.RequentialEstimator` trains a
  student on forecasts sampled from the teacher and estimates the
  cumulative teacher–student KL before the student updates. Its finite
  ORC mode transmits indices into the student's seeded proposal stream.
* :class:`episynth.estimators.v_information.VInformationEstimator` trains two Moirai
  models with shared training-set normalization, selects checkpoints on the validation
  set, and compares paired losses on the test set. The conditional predictor can
  ignore the context.

How estimators use the trainer
------------------------------

The prequential estimator uses the shared ``Trainer`` and its ``compute_loss`` method.
The requential estimator owns separate teacher and student optimizers so that the teacher can train on real windows during projection recovery while the student and its message stream pause.

CLI
---

The :mod:`episynth.train` CLI reads ``data``, ``spec``, ``model``, and
``train`` from a JSON configuration. The optional ``estimator`` field
defaults to ``prequential``. Its constructor arguments are in
``estimator_config``. Override a field with ``--set section.field=value``.
Runs record the resolved configuration in ``run.json`` and the
measurement in ``estimator_result.json``.

See :doc:`quickstart` for a complete command and
:doc:`api/training` for the configuration fields.
