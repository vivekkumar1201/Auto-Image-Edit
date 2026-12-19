#!/bin/bash
# Rebuild the V2 manuscript: figures -> PDF (latexmk) -> Word (pandoc, PNG figures) -> Overleaf ZIP.
# Figures 1, 2 and 8 need the ReS photos and depth cache; pass DATA and CACHE to regenerate them.
set -eu
cd "$(dirname "$0")"
ROOT=../..
if [[ $# == 2 ]]; then
    (cd "$ROOT" && PYTHONPATH=. python paper/v2/figures/make_figures.py --data "$1" --cache "$2")
fi
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
tmp=$(mktemp -d)
# Word: PNG figures; IEEEtran-only macros rewritten for pandoc (drop cap, keyword block).
sed -e 's/\(\\includegraphics\[[^]]*\]{fig[^}]*\)\.pdf}/\1.png}/' \
    -e 's/\\IEEEPARstart{\([^}]*\)}{\([^}]*\)}/\1\2/' \
    -e 's/\\begin{IEEEkeywords}/\\noindent\\textbf{Index Terms---}/' -e 's/\\end{IEEEkeywords}//' \
    manuscript.tex > "$tmp/manuscript.tex"
pandoc "$tmp/manuscript.tex" -s --citeproc --bibliography=references.bib --resource-path=figures -o manuscript.docx
rm -r "$tmp"
(cd "$ROOT" && python downloads/package.py)
