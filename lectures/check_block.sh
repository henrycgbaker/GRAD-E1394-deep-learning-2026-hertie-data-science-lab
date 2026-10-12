#!/usr/bin/env bash
# Usage: lectures/check_block.sh NN   — renders ONLY block NN as a deck + handout in a temp dir and reports overflowing slides.
set -e
NN=$1; L=$(cd "$(dirname "$0")" && pwd); case $NN in 0[1-5]) D=01_day-1-foundations;; 0[6-9]) D=02_day-2-sequences-to-practice;; *) echo "block 01..09"; exit 1;; esac
F=$(ls $L/$D/${NN}_*.qmd); T=$(mktemp -d)/lectures/$D; mkdir -p $T; cp -r $L/../_theme $T/../../_theme; [ -d $L/../assets ] && cp -r $L/../assets $T/../../assets
awk 'BEGIN{p=1} /^\{\{< include/{if(p){p=0}} p' $L/$D/slides.qmd > $T/slides.qmd   # header (+ any preamble) only
echo "{{< include $(basename $F) >}}" >> $T/slides.qmd; cp $F $T/
[ -n "$MATHJAX_LOCAL" ] && sed -i "s#url: https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js#url: $MATHJAX_LOCAL#; s#include-in-header: ../../_theme/include.html#include-in-header: ../../_theme/include-local.html#" $T/slides.qmd && cp $L/../_theme/include-local.html $T/../../_theme/ 2>/dev/null || true
(cd $T && quarto render slides.qmd --to revealjs 2>&1 | grep -iE 'error|warn' | grep -v 'Kernel is running' || true)
(cd $T && quarto render slides.qmd --to html 2>&1 | grep -iE 'error' || true)
python3 - "$T/slides.html" <<'PY'
import asyncio, sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={'width':1280,'height':720})
        await pg.goto('file://'+sys.argv[1], wait_until='networkidle'); await pg.wait_for_timeout(1500)
        n=await pg.evaluate("Reveal.getSlides().length"); bad=[]
        for i in range(n):
            r=await pg.evaluate(f"""() => {{ const s=Reveal.getSlides()[{i}]; const ix=Reveal.getIndices(s); Reveal.slide(ix.h, ix.v);
                return [s.scrollHeight, Reveal.getConfig().height, (s.querySelector('h1,h2')||{{}}).innerText||'', s.querySelectorAll('.fragment').length]; }}""")
            await pg.wait_for_timeout(25)
            if r[0]>r[1]*1.03: bad.append((i,r[0],r[2][:60]))
        frags=await pg.evaluate("document.querySelectorAll('.reveal .fragment').length")
        print(f"{n} slides, {frags} fragments, {len(bad)} overflowing")
        for x in bad: print("  OVERFLOW", x)
        await b.close()
asyncio.run(main())
PY
echo "rendered: $T/slides.html  $T/handout.html"
