episynth
========

``episynth`` is a Python library for generating synthetic time series,
training probabilistic forecasters, and estimating epiplexity from training
runs. You can also supply your own fixed-length, univariate series through a
Python adapter.

Try it on CPU
-------------

Install from GitHub in your Python environment:

.. code-block:: bash

   python -m pip install git+https://github.com/intsystems/episynth.git

Generate two series, one per seed:

.. code-block:: python

   from episynth.generators import Waveform

   series = Waveform(length=64).generate([0, 1])
   print(series.shape)  # (2, 64)

This example needs no GPU, pretrained model, or dataset download. For Python
and environment setup, see :doc:`installation`.

Choose your next step
---------------------

* :doc:`quickstart` trains a small CPU forecaster and recomputes its prequential
  estimate of epiplexity from saved losses.
* :doc:`generators` lists built-in generators, explains how to save a corpus,
  and points to the adapter for your own series.
* :doc:`measurements` explains what prequential coding, requential coding,
  and predictive V-information each measure.
* :doc:`demo` includes a CPU notebook and a worked example using prepared
  observations.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Guides

   generators
   measurements
   demo

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Reference

   api

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Project

   info
   technical-report
   experiments

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Development

   extending
   contributing
