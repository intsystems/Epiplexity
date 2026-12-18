"""Sphinx configuration; builds work from any current directory."""

import sys
from pathlib import Path
from shutil import copyfile

from sphinx.errors import SphinxError

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import episynth  # noqa: E402

project = "episynth"
copyright = "2026, episynth contributors"
author = "episynth contributors"
version = release = episynth.__version__
root_doc = "index"
language = "en"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autoclass_content = "both"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
exclude_patterns = []
html_theme = "sphinx_rtd_theme"
html_title = "episynth documentation"
html_static_path = ["_static"]
html_css_files = ["technical-report.css"]
html_baseurl = "https://intsystems.github.io/episynth/"
html_context = {
    "display_github": True,
    "github_user": "intsystems",
    "github_repo": "episynth",
    "github_version": "main",
    "conf_py_path": "/doc/source/",
}


def _hide_generated_source_link(_app, _page, _template, context, doctree):
    if doctree is None:
        context["display_vcs_links"] = False


def _copy_technical_report(app, exception):
    if exception is not None or app.builder.format != "html":
        return

    # Publish the tracked report PDF on every build, including incremental ones.
    source = _REPO_ROOT / "publications" / "technical_report" / "main.pdf"
    if not source.is_file():
        raise SphinxError(f"Technical report PDF is missing: {source}")
    dest = Path(app.outdir) / "_static" / "episynth-technical-report.pdf"
    copyfile(source, dest)


def setup(app):
    app.connect("html-page-context", _hide_generated_source_link)
    app.connect("build-finished", _copy_technical_report)
