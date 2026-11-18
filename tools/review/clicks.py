"""Look at a rendered deck click by click, and make two checks the overflow tool does not.

    uv run --with playwright --with pillow python tools/review/clicks.py DECK.html [N ...] [--out DIR] [--overview]

N = slide numbers as printed on the slides (1-based). For each one:
  DIR/clicks-NNN.jpg  every click state of the slide side by side (state 0 = as the slide opens)
  the size of each picture in the final state, in slide px: a picture the fit has squeezed shows up here
--overview also writes DIR/overview-NN.jpg: every slide of the deck in its final state, 16 to a sheet, numbered.
Use it to scan a whole session, then ask for the click sheets of the slides that need a closer look.
Always, for the whole deck: the code blocks whose text runs past the right edge of its box (the overflow
check only looks at height, so a clipped code line passes it).
Drives the installed Google Chrome, like overflow.py.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

VIEW = {"width": 1050, "height": 700}  # the decks' own size: one screen px per slide px

LAST_CLICK = """(i) => { const s = Reveal.getSlides()[i];
  return Math.max(-1, ...[...s.querySelectorAll('.fragment')].map(f => +f.dataset.fragmentIndex)); }"""
GOTO = "([i, f]) => { const ix = Reveal.getIndices(Reveal.getSlides()[i]); Reveal.slide(ix.h, ix.v, f); }"
PICTURES = """(i) => { const s = Reveal.getSlides()[i], sc = Reveal.getScale();
  return [...s.querySelectorAll('img')].filter(e => !e.closest('.notes') && e.getClientRects().length).map(e => {
    const r = e.getBoundingClientRect(); return [e.getAttribute('src').split('/').pop(), Math.round(r.width / sc), Math.round(r.height / sc)]; }); }"""
CLIPPED_CODE = """() => Reveal.getSlides().map((s, i) => { const ix = Reveal.getIndices(s); Reveal.slide(ix.h, ix.v, 99);
  return [...s.querySelectorAll('pre code')].filter(e => !e.closest('.notes') && e.getClientRects().length).map(e => {
    const r = document.createRange(); r.selectNodeContents(e);
    const box = (e.closest('div.sourceCode') || e.closest('pre')).getBoundingClientRect();
    return [i + 1, (s.querySelector('h2,h1') || {}).textContent || '', Math.round((r.getBoundingClientRect().right - box.right) / Reveal.getScale())];
  }).filter(x => x[2] > -4); }).flat()"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck", type=Path)
    ap.add_argument("slides", type=int, nargs="*")
    ap.add_argument("--out", type=Path, default=Path("clicks"))
    ap.add_argument("--overview", action="store_true")
    a = ap.parse_args()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=VIEW)
        page.goto(a.deck.resolve().as_uri(), wait_until="load", timeout=120_000)
        page.wait_for_function("window.Reveal && Reveal.isReady()")
        page.evaluate("() => window.MathJax?.startup?.promise ?? true")
        page.evaluate("""() => Promise.all([...document.querySelectorAll('img')].map(img => {
            if (img.dataset.src) img.src = img.dataset.src;
            return img.complete ? true : new Promise(done => { img.onload = img.onerror = done; }); }))""")
        page.wait_for_timeout(1500)  # the fit script settles

        if a.slides or a.overview:
            a.out.mkdir(parents=True, exist_ok=True)
        if a.overview:
            total, per, w, h = page.evaluate("Reveal.getSlides().length"), 16, 520, 347
            for start in range(0, total, per):
                sheet = Image.new("RGB", (4 * w, 4 * h), "white")
                for k, i in enumerate(range(start, min(start + per, total))):
                    page.evaluate(GOTO, [i, 99])
                    page.wait_for_timeout(200)
                    im = Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((w, h))
                    d = ImageDraw.Draw(im)
                    d.rectangle([0, 0, w - 1, h - 1], outline="#888")
                    d.rectangle([0, 0, 34, 16], fill="black")
                    d.text((4, 3), str(i + 1), fill="yellow")
                    sheet.paste(im, ((k % 4) * w, (k // 4) * h))
                sheet.save(a.out / f"overview-{start // per:02d}.jpg", quality=78)
            print(f"overview: {total} slides -> {a.out}/overview-NN.jpg")
        for n in a.slides:
            i = n - 1
            shots = []
            for f in range(-1, page.evaluate(LAST_CLICK, i) + 1):
                page.evaluate(GOTO, [i, f])
                page.wait_for_timeout(250)
                im = Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((700, 467))
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 699, 466], outline="#888")
                d.rectangle([0, 0, 60, 16], fill="black")
                d.text((4, 3), f"{n}:{f + 1}", fill="yellow")
                shots.append(im)
            cols = 3 if len(shots) > 4 else 2
            sheet = Image.new("RGB", (cols * 700, -(-len(shots) // cols) * 467), "white")
            for k, im in enumerate(shots):
                sheet.paste(im, ((k % cols) * 700, (k // cols) * 467))
            sheet.save(a.out / f"clicks-{n:03d}.jpg", quality=80)
            pics = ", ".join(f"{name} {w}x{h}" for name, w, h in page.evaluate(PICTURES, i))
            print(f"slide {n}: {len(shots) - 1} clicks -> {a.out / f'clicks-{n:03d}.jpg'}" + (f"  | pictures: {pics}" if pics else ""))

        clipped = page.evaluate(CLIPPED_CODE)
        print(f"code running past its box: {len(clipped)}")
        for n, title, px in clipped:
            print(f"  slide {n:>3}  {px:+d} px  {title[:70]}")
        browser.close()


if __name__ == "__main__":
    main()
