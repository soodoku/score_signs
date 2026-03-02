#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="${1:-..}"
PAPER_TEX="$PAPER_DIR/pairwise_cje_paper.tex"
PAPER_BASENAME="pairwise_cje_paper"

if [[ ! -f "$PAPER_TEX" ]]; then
  echo "Could not find $PAPER_TEX" >&2
  exit 1
fi

cd "$PAPER_DIR"
pdflatex -interaction=nonstopmode "$PAPER_BASENAME.tex" >/tmp/pairwise_cje_pdflatex_1.log
bibtex "$PAPER_BASENAME" >/tmp/pairwise_cje_bibtex.log
pdflatex -interaction=nonstopmode "$PAPER_BASENAME.tex" >/tmp/pairwise_cje_pdflatex_2.log
pdflatex -interaction=nonstopmode "$PAPER_BASENAME.tex" >/tmp/pairwise_cje_pdflatex_3.log

echo "Built $PAPER_DIR/$PAPER_BASENAME.pdf"
