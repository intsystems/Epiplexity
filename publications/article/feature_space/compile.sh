#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
for i in 1 2; do
    pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build supplement.tex >build/tex.log || { tail -25 build/tex.log; exit 1; }
done
grep -E 'Overfull|Missing character|Warning:|Output written' build/supplement.log || true
cp build/supplement.pdf supplement.pdf
