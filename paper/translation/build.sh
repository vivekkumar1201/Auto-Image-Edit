#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
# Requires Pandoc, XeLaTeX, the LaTeX packages listed in preamble.tex and Liberation fonts.
pandoc manuscript.md -s -o manuscript.pdf --pdf-engine=xelatex -H preamble.tex -V geometry:margin=0.83in -V geometry:headsep=15pt -V papersize:a4 -V fontsize=11pt -V mainfont='Liberation Serif' -V sansfont='Liberation Sans' -V colorlinks=true -V urlcolor=sea
pandoc manuscript.md -o manuscript.docx
