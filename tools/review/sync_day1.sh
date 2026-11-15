#!/usr/bin/env bash
# Rebuild the Day 1 .qmd files from markdown exports of the SSOT doc tabs, then render deck + handout.
# Usage: tools/review/sync_day1.sh EXPORT_DIR   (EXPORT_DIR holds s0.md ... s4.md, one per doc tab)
# Pictures resolve through tools/review/doc-image-map.tsv (doc blob -> assets/figures file); add rows for new ones.
set -euo pipefail
cd "$(dirname "$0")/../.."
X=$1; L=lectures/01_day-1-foundations; M=tools/review/doc-image-map.tsv
# pictures with a script are built, not committed: build them once (FIGS=1 forces a rebuild)
[[ -d assets/figures/doc && -z ${FIGS:-} ]] || .venv/bin/python tools/figures/doc/build.py
run() { .venv/bin/python tools/review/doc_to_qmd.py "$@" --image-map "$M"; }
run "$X/s0.md" $L/00_intro-and-outline.qmd     --tab s0 --anchor sec-00 --drop-title
run "$X/s1.md" $L/01_what-is-deep-learning.qmd --tab s1 --anchor sec-01
run "$X/s2.md" $L/02_engine-inference.qmd      --tab s2 --anchor sec-02
run "$X/s3.md" $L/03_engine-training.qmd       --tab s3 --anchor sec-03
run "$X/s4.md" $L/04_spatial-data-cnns.qmd     --tab s4 --anchor sec-04
[[ ${NO_RENDER:-} ]] || QUARTO_PYTHON=.venv/bin/python quarto render $L/slides.qmd
