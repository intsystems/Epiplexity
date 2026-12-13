"""Compile and check the research article and its standalone supplement."""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def build_supplement():
    folder = HERE / "temporal_identifiability"
    for _ in range(2):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
            cwd=folder,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise SystemExit(result.stdout + result.stderr)
    log = (folder / "supplement.log").read_text(encoding="utf-8", errors="replace")
    pages = re.search(r"Output written on supplement\.pdf \((\d+) pages?", log)
    issues = re.findall(r"[^\n]*(?:undefined|Overfull|LaTeX Error|Rerun to get)[^\n]*", log)
    if not pages or issues:
        raise SystemExit(f"Supplement check failed. See supplement.log. {issues}")
    print(f"Built {folder.name}/supplement.pdf ({pages.group(1)} pages).")


if __name__ == "__main__":
    from build_document import build

    build(HERE, max_pages=19)
    build_supplement()
