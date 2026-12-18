episynth
========

The practical goal is to train a time-series foundation model on high-quality
synthetic data and select productive data generators. A generator is productive
when its pretraining data improve forecasting on real datasets under a fixed
training-data budget. ``episynth`` compares generators through controlled training
and GIFT-Eval evaluation, and tests epiplexity-based measurements as selection
signals. The current experiments use a small Moirai model. The project repository is
`intsystems/episynth <https://github.com/intsystems/episynth>`_. Read the
:doc:`technical-report` for the library interfaces, measurement methods,
and worked examples.

Generate two series on CPU
--------------------------

.. code-block:: bash

   python -m pip install git+https://github.com/intsystems/episynth.git
   python -c "from episynth.generators import Chaotic; print(Chaotic(length=64).generate([0, 1]).shape)"

The result is ``(2, 64)``, one row of 64 observations per seed.
See :doc:`installation` for development and test commands.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   info
   installation
   demo
   technical-report

.. toctree::
   :maxdepth: 2
   :caption: Design and experiments

   architecture
   generators
   measurements
   stack
   extending
   experiments

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
