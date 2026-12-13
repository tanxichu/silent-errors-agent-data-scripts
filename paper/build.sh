#!/bin/bash
# Compute the numbers, then compile the supplement and the article.
cd "$(dirname "$0")/.." && python paper/paper_numbers.py && cd paper || exit 1
for i in 1 2; do pdflatex -interaction=nonstopmode supp.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; done
pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex | grep -E '^!|Output written'
