#!/usr/bin/env bash
# Render the site from Claude's Linux VM (Cowork). Not needed on the Mac: use `make` there.
# Why: the VM can't use the Mac .venv, and Quarto's cache DB can't lock files on the mounted
# folder, so we sync sources to VM scratch, render there, and copy _site/ back.
# Usage: tools/claude_render.sh [targets...]   (no args = whole site; targets are rendered one at a time)
# Safety: the build _site is seeded from the real one first (so a partial render never invents a
# placeholder index.html), and a Quarto "Redirect to" stub is never copied back.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
ENV="$HOME/qenv"; B="$HOME/build/dl-workshop-2026"
if [ ! -x "$ENV/bin/quarto" ]; then                      # one-off per VM session (~1 min)
  python3 -m venv "$ENV"
  "$ENV/bin/pip" install -q quarto-cli numpy matplotlib jupyter pyyaml
fi
export PATH="$ENV/bin:$PATH" QUARTO_PYTHON="$ENV/bin/python"
mkdir -p "$B"
rsync -a --delete --exclude=.venv --exclude=_site --exclude=_executed --exclude=.quarto \
      --exclude='data/' --exclude=checkpoints --exclude=_freeze "$SRC/" "$B/"
mkdir -p "$B/_site" && [ -d "$SRC/_site" ] && rsync -a "$SRC/_site/" "$B/_site/"
cd "$B"
if [ $# -eq 0 ]; then quarto render; else for t in "$@"; do quarto render "$t"; done; fi
STUBS=$(grep -rlis --include=*.html '<title>Redirect to' _site || true)
[ -n "$STUBS" ] && echo "Not copying redirect stubs: $STUBS"
rsync -a $(for s in $STUBS; do echo --exclude="${s#_site/}"; done) "$B/_site/" "$SRC/_site/"
echo "Rendered with Quarto $(quarto --version); output copied to _site/"
