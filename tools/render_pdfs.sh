#!/usr/bin/env bash
# Quarto post-render hook (_quarto.yml): print a PDF next to every deck and handout just rendered,
# so _site/lectures/*/{slides,handout}.pdf always match the latest HTML. Drives the installed Google
# Chrome through Playwright (no browser download); skips quietly where Chrome or uv is missing
# (e.g. the Cowork VM). By hand: tools/render_pdfs.sh   (= every deck and handout in _site/)
set -euo pipefail
cd "$(dirname "$0")/.."
[ "${RENDER_PDFS:-1}" = 0 ] && exit 0   # make preview: no PDFs on every save
command -v uv >/dev/null || { echo "render_pdfs: no uv, skipping PDFs"; exit 0; }
# Quarto lists this render's outputs in QUARTO_PROJECT_OUTPUT_FILES (newline-separated).
FILES="${QUARTO_PROJECT_OUTPUT_FILES:-$(ls _site/lectures/*/slides.html _site/lectures/*/handout.html)}"
FILES=$(echo "$FILES" | grep -E 'lectures/[^/]+/(slides|handout)\.html$' || true)
[ -n "$FILES" ] || exit 0
uv run -q --with playwright python - $FILES <<'PY'
import sys
from pathlib import Path
from playwright.sync_api import Error, sync_playwright
MATHJAX = "() => window.MathJax?.startup?.promise ?? true"
with sync_playwright() as p:
    try: b = p.chromium.launch(channel="chrome")
    except Error: print("render_pdfs: no Google Chrome, skipping PDFs"); sys.exit(0)
    for f in map(Path, sys.argv[1:]):
        if not f.exists(): continue
        deck = f.name == "slides.html"
        pg = b.new_page()
        pg.goto(f.resolve().as_uri() + ("?print-pdf" if deck else ""), wait_until="load", timeout=120_000)
        if deck: pg.wait_for_selector(".pdf-page", state="attached", timeout=60_000)  # reveal's print layout
        pg.evaluate(MATHJAX); pg.wait_for_timeout(500)
        pg.pdf(path=f.with_suffix(".pdf"), prefer_css_page_size=True, print_background=True)
        print(f"render_pdfs: {f.with_suffix('.pdf')}"); pg.close()
    b.close()
PY
