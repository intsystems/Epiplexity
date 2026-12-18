.. _installation-and-deployment:

Installation
============

Requirements
------------

Use Python 3.10 or later and Git. The package requires PyTorch 2.0 or later.
A CPU is enough for the quickstart and small examples. Install into an
environment with your chosen CPU or CUDA PyTorch build if you need to
control which build is used.

Install the library
-------------------

In a virtual environment on macOS or Linux:

.. code-block:: bash

   python -m venv .venv
   . .venv/bin/activate
   python -m pip install git+https://github.com/intsystems/episynth.git
   python -c "import episynth; print(episynth.__version__)"

On Windows, run the environment's Python directly in PowerShell:

.. code-block:: powershell

   py -3 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install git+https://github.com/intsystems/episynth.git
   .\.venv\Scripts\python.exe -c "import episynth; print(episynth.__version__)"

Use the same Python executable in the :doc:`quickstart`. That example
needs neither pretrained Moirai weights nor a GIFT-Eval dataset.

.. _full-test-suite:
.. _build-and-view-documentation-locally:
.. _publish-with-github-pages:
.. _if-the-site-returns-404:

Installation from a checkout
----------------------------

.. raw:: html

   <span id="development"></span>

See :doc:`contributing` to install development dependencies, run the tests,
or build and publish the documentation. Optional forecast-evaluation
checks require a local benchmark snapshot and compatible model weights.
