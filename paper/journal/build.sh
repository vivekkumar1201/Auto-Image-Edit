#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
for i in 1 2; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build manuscript.tex >build/typeset.log || { tail -30 build/typeset.log; exit 1; }
done
cp build/manuscript.pdf manuscript.pdf
python3 study/word.py
