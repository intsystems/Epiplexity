Contributing
============

Develop from a checkout
-----------------------

Use `uv <https://docs.astral.sh/uv/>`_ to install the locked development
environment:

.. code-block:: bash

   git clone https://github.com/intsystems/episynth.git
   cd episynth
   uv sync --locked --extra dev
   uv run --no-sync pytest tests/
   uv run --no-sync ruff check src/ tests/ experiments/demos/ doc/source/conf.py

Use ``--system-certs`` with ``uv sync`` on a network that requires system
TLS certificates. For slow downloads, set ``UV_HTTP_TIMEOUT=300`` and
``UV_CONCURRENT_DOWNLOADS=4``.

.. _optional-integration-checks:

Optional integration checks
---------------------------

Some tests need POSIX file locking. To include the forecast checks that
use external assets, run on Linux with a local GIFT-Eval dataset and a
directory containing Moirai-Small's ``model.safetensors``:

.. code-block:: bash

   export GIFT_EVAL_DIR=/path/to/GiftEval
   export MOIRAI_SMALL_DIR=/path/to/Moirai-Small
   uv run --no-sync pytest tests/episynth -q -rs

.. _build-docs:

Build the docs
--------------

.. code-block:: bash

   uv run --no-sync sphinx-build -b html -W --keep-going doc/source doc/_build
   python -m http.server 8000 --directory doc/_build

Open ``http://127.0.0.1:8000/``. The site includes API documentation built
from the actual classes and functions and a build copy of the technical
report. Sphinx needs the installed runtime dependencies for its imports.
It does not need a GPU, pretrained weights, or the GIFT-Eval dataset.

.. _publish-docs:

Publish with GitHub Pages
-------------------------

Pushes and pull requests to ``main`` build and check the docs. Publication
is manual. A repository administrator sets **Settings → Pages → Source**
to **GitHub Actions**. To deploy a reviewed revision, go to
**Actions → docs → Run workflow**, select ``main``, and start the workflow.
The public URL is reported by the deploy job. The repository's rules may
require approval in the ``github-pages`` environment.

If a separate Jekyll workflow deploys a 404, check the Pages source
setting. Publishing a branch directly does not run the Sphinx build.

.. toctree::
   :maxdepth: 1

   architecture
   stack
