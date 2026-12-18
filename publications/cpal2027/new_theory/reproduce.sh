#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mode=${1:-all}
case "$mode" in
    data|all)
        python shift.py
        python coding.py
        python scenery.py
        python checks.py
        python learning.py
        python endpoint.py
        python archive.py
        ;;
    pdf|figures) ;;
    *) echo 'Usage: bash reproduce.sh [data|figures|pdf|all]' >&2; exit 2 ;;
esac
if [ "$mode" != pdf ]; then
    python tables.py
    python figures.py
fi
if [ "$mode" = pdf ] || [ "$mode" = all ]; then
    for name in main short; do
        for pass in 1 2; do
            pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" >/dev/null || { tail -n 40 "$name.log"; exit 1; }
        done
        grep 'Output written' "$name.log"
    done
fi
