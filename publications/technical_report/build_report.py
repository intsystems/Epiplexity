"""Compile and check the library report."""

from pathlib import Path

from build_document import build

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    build(HERE, max_pages=8)
