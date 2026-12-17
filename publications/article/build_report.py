"""Build the article and check its two standalone supplements."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "technical_report"))


def build_supplement(name: str, *, check_only: bool = False) -> None:
    folder = HERE / name
    out = folder
    command = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error"]
    if check_only:
        out = folder / "build"
        out.mkdir(exist_ok=True)
        command.append("-output-directory=build")
    command.append("supplement.tex")
    for _ in range(2):
        result = subprocess.run(
            command,
            cwd=folder,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise SystemExit(result.stdout + result.stderr)
    log = (out / "supplement.log").read_text(encoding="utf-8", errors="replace")
    pages = re.search(r"Output written on (?:build/)?supplement\.pdf \((\d+) pages?", log)
    issues = re.findall(
        r"[^\n]*(?:undefined|Overfull|LaTeX Error|Missing character|Rerun to get)[^\n]*",
        log,
    )
    if not pages or issues:
        raise SystemExit(f"{name} check failed. See {out / 'supplement.log'}. {issues}")
    print(
        f"Built {name}/{(out / 'supplement.pdf').relative_to(folder)}"
        f" ({pages.group(1)} pages)."
    )


if __name__ == "__main__":
    from build_document import build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Build all three PDFs under build/ without replacing tracked artifacts.",
    )
    args = parser.parse_args()
    build(HERE, max_pages=19, check_only=args.check)
    build_supplement("temporal_identifiability", check_only=args.check)
    if args.check:
        build_supplement("feature_space", check_only=True)
