"""Build a publication and verify references, layout, and its page budget."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def build(folder: Path, max_pages: int, *, check_only: bool = False):
    folder = folder.resolve()
    out = folder / "build" if check_only else folder
    out.mkdir(exist_ok=True)
    latex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error"]
    env = None
    if check_only:
        latex.append("-output-directory=build")
        env = os.environ.copy()
        env["BIBINPUTS"] = str(folder) + os.pathsep + env.get("BIBINPUTS", "")
    latex.append("main.tex")
    for command in (latex, ["bibtex", "main"], latex, latex):
        result = subprocess.run(
            command,
            cwd=out if command[0] == "bibtex" else folder,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise SystemExit(result.stdout + result.stderr)
    log = (out / "main.log").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Output written on (?:build/)?main\.pdf \((\d+) pages?", log)
    if match is None:
        raise SystemExit("Could not verify the PDF page count")
    pages = int(match.group(1))
    warnings = re.findall(
        r"[^\n]*(?:undefined|Overfull|LaTeX Error|Missing character|Rerun to get)[^\n]*",
        log,
    )
    if pages > max_pages or warnings:
        raise SystemExit(
            f"Build check failed: {pages} pages (limit {max_pages});"
            f" {warnings}"
        )
    bibliography = (out / "main.bbl").read_text(encoding="utf-8")
    hashes = {}
    for name in ("main.pdf", "main.tex", "references.bib"):
        content = ((out if name == "main.pdf" else folder) / name).read_bytes()
        if name != "main.pdf":
            # Match the Git text representation regardless of checkout settings.
            content = content.replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(content).hexdigest()
    record = {
        "pages": pages,
        "max_pages": max_pages,
        "includes_bibliography_and_appendix": True,
        "bibliography_entries": len(re.findall(r"\\bibitem", bibliography)),
        "unresolved_references": False,
        "overfull_boxes": False,
        "sha256": hashes,
    }
    record_dir = out if check_only else folder / "data"
    (record_dir / "build_verification.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Built {folder.name}/{(out / 'main.pdf').relative_to(folder)}: {pages} pages,"
        f" {record['bibliography_entries']} references."
    )
