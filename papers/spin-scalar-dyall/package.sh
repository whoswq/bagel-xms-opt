#!/usr/bin/env bash
# Run from any directory with an unused staging path.
set -euo pipefail
stage=$(realpath -m "${1:?provide an unused staging path}")
cd "$(dirname "$0")"
paper=$PWD
python3 -B data/prepare.py --check
mkdir "$stage"
mkdir -p "$stage"/{pdf,source/figures,standalone}
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$stage/pdf" main.tex
mapfile -t sections < <(sed -n 's/^\\input{\([^}]*\)}.*/\1.tex/p' main.tex)
mapfile -t figures < <(sed -n 's/.*\\includegraphics.*{\(figures\/[^}]*\)}.*/\1/p' "${sections[@]}")
cp main.tex "${sections[@]}" references.bib "$stage/pdf/main.bbl" "$stage/source/"
cp "${figures[@]}" "$stage/source/figures/"
(
  cd "$stage/source"
  tar --owner=0 --group=0 --numeric-owner -czf "$stage/arxiv-source.tar.gz" \
    main.tex "${sections[@]}" main.bbl references.bib "${figures[@]}"
)
(
  cd "$stage/standalone"
  tar -xzf "$stage/arxiv-source.tar.gz"
  for pass in 1 2 3; do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > "pass$pass.log"
  done
  if grep -Ei 'overfull|undefined (references|citations)|LaTeX Warning|Package natbib Warning|Missing character' main.log; then
    exit 1
  fi
  pdftotext -layout "$stage/pdf/main.pdf" "$stage/compiled.txt"
  pdftotext -layout main.pdf "$stage/standalone.txt"
  cmp "$stage/compiled.txt" "$stage/standalone.txt"
  cp main.pdf "$paper/spin-scalar-dyall.pdf"
)
cp "$stage/arxiv-source.tar.gz" "$paper/"
