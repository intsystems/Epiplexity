.. _public-api:

API reference
=============

Use the generator classes to create series, ``WindowSpec`` to specify
a forecasting task, and ``episynth.estimators.build(name)`` to choose a
measurement. The pages below document public classes, functions, and
configuration fields. Private helpers whose names start with an
underscore are internal, except the adapter hook described in
:ref:`using-your-own-series`.

.. automodule:: episynth

.. toctree::
   :maxdepth: 1

   api/generators
   api/windows
   api/model
   api/training
   api/estimators
   api/analysis
   api/evaluation
   api/checks
