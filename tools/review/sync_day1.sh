#!/usr/bin/env bash
# Rebuild the Day 1 .qmd files from markdown exports of the SSOT doc tabs, then render deck + handout.
# Usage: tools/review/sync_day1.sh EXPORT_DIR   (EXPORT_DIR holds s0.md ... s4.md, one per doc tab)
# Skips work that is up to date: figure scripts whose inputs are unchanged, and the render when no
# .qmd, theme file or picture changed (FIGS=1 / FORCE_RENDER=1 force them).
# Pictures resolve through tools/review/doc-image-map.tsv (doc blob -> assets/figures file); add rows for new ones.
set -euo pipefail
cd "$(dirname "$0")/../.."
X=$1; L=lectures/01_day-1-foundations; M=tools/review/doc-image-map.tsv
# pictures with a script are built, not committed; only scripts whose inputs changed rerun (FIGS=1: all)
.venv/bin/python tools/figures/doc/build.py ${FIGS:+--force}
run() { .venv/bin/python tools/review/doc_to_qmd.py "$@" --image-map "$M"; }
run "$X/s0.md" $L/00_intro-and-outline.qmd     --tab s0 --anchor sec-00 --drop-title
run "$X/s1.md" $L/01_what-is-deep-learning.qmd --tab s1 --anchor sec-01
run "$X/s2.md" $L/02_engine-inference.qmd      --tab s2 --anchor sec-02
run "$X/s3.md" $L/03_engine-training.qmd       --tab s3 --anchor sec-03
run "$X/s4.md" $L/04_spatial-data-cnns.qmd     --tab s4 --anchor sec-04
[[ ${NO_RENDER:-} ]] && exit 0

# Render only when something the deck is built from changed: the .qmd files, the theme, or a picture
# they use. The fingerprint sits next to the outputs in _site/ (git-ignored). FORCE_RENDER=1 overrides.
OUT=_site/$L; STAMP=$OUT/.render-stamp
key=$( { cat $L/*.qmd _theme/*; grep -oh '\.\./\.\./assets/[^)]*' $L/*.qmd | sort -u | sed 's#^\.\./\.\./##' | xargs cat; } | shasum -a 256 | cut -d' ' -f1)
if [[ -z ${FORCE_RENDER:-} && -f $OUT/slides.html && -f $OUT/handout.html && "$(cat "$STAMP" 2>/dev/null)" == "$key" ]]; then
  echo "render skipped: nothing the deck uses has changed (FORCE_RENDER=1 to render anyway)"
  exit 0
fi
QUARTO_PYTHON=.venv/bin/python quarto render $L/slides.qmd
echo "$key" > "$STAMP"
