"""Overflow check: which slides of a rendered deck run past the bottom of the slide.

    uv run --with playwright python tools/review/overflow.py [DECK.html ...] [--shots DIR] [--json FILE]

Without decks: the dev decks (lectures/*/_dev-s*.html) and every
_site/lectures/*/slides.html that exists. Drives the installed Google Chrome (as tools/render_pdfs.sh
does). Each slide is measured at every click step (so each stage of a build counts) and its tallest
state is compared with the slide height. Slides that fit but carry a wall of text, and empty slides,
are listed as well. Exit status 1 when any slide overflows.

--shots DIR  also save a picture of every slide in its final state (DIR/<deck>/NNN.jpg)
--json FILE  write the full per-slide measurements
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1.02  # a slide may run 2% over before it counts
DENSE_WORDS = 110  # more words than this on one slide is a wall of text
SHRUNK = 0.8  # scale-to-fit (_theme/include.html) drew the slide smaller than this: a candidate to split

MEASURE = """(i) => {
  const s = Reveal.getSlides()[i];
  const ix = Reveal.getIndices(s), H = Reveal.getConfig().height;
  const steps = Math.max(0, ...[...s.querySelectorAll('.fragment')].map(f => +f.dataset.fragmentIndex || 0)) +
                (s.querySelector('.fragment') ? 1 : 0);
  let h = 0, at = 0;
  for (let f = -1; f < steps; f++) {
    Reveal.slide(ix.h, ix.v, f);
    const top = s.getBoundingClientRect().top, scale = Reveal.getScale();
    let bottom = s.scrollHeight;
    for (const k of s.children) {
      if (k.tagName === 'ASIDE' || getComputedStyle(k).display === 'none') continue;
      bottom = Math.max(bottom, (k.getBoundingClientRect().bottom - top) / scale);
    }
    if (bottom > h) { h = bottom; at = f + 1; }
  }
  const title = (s.querySelector('h1, h2') || {}).innerText || '';
  return {i, title: title.replace(/\\s+/g, ' ').trim(), height: Math.round(h), limit: H, clicks: steps, tallest_at_click: at,
          pictures: s.querySelectorAll('img, video').length, words: s.innerText.trim().split(/\\s+/).length,
          fit: +(s.dataset.hbFit || 1)};
}"""


def default_decks() -> list[Path]:
    return [*sorted((ROOT / "lectures").glob("*/_dev-s*.html")),
            *sorted((ROOT / "_site" / "lectures").glob("*/slides.html"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("decks", nargs="*", type=Path)
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    decks = a.decks or default_decks()
    if not decks:
        sys.exit("no rendered deck found: run `tools/review/deck.py dev` first")

    report: dict[str, list[dict]] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 853})
        for deck in decks:
            name = deck.parent.name + "/" + deck.name if deck.name == "slides.html" else deck.stem.removeprefix("_dev-")
            page.goto(deck.resolve().as_uri(), wait_until="load", timeout=120_000)
            page.wait_for_function("window.Reveal && Reveal.isReady()")
            page.evaluate("() => window.MathJax?.startup?.promise ?? true")
            # reveal.js loads the pictures of far-off slides lazily: load them all, or they measure as nothing
            page.evaluate("""() => Promise.all([...document.querySelectorAll('img')].map(img => {
                if (img.dataset.src) img.src = img.dataset.src;
                return img.complete ? true : new Promise(done => { img.onload = img.onerror = done; });
            }))""")
            page.wait_for_timeout(500)
            slides = []
            for i in range(page.evaluate("Reveal.getSlides().length")):
                slides.append(page.evaluate(MEASURE, i))
                if a.shots:
                    out = a.shots / name.replace("/", "-")
                    out.mkdir(parents=True, exist_ok=True)
                    page.wait_for_timeout(100)
                    page.screenshot(path=out / f"{i:03d}.jpg", type="jpeg", quality=60)
            report[name] = slides
        browser.close()

    total = 0
    for name, slides in report.items():
        over = [s for s in slides if s["height"] > s["limit"] * TOLERANCE]
        total += len(over)
        print(f"{name}: {len(slides)} slides, {len(over)} overflowing")
        for s in over:
            print(f"  slide {s['i'] + 1:>3}  {s['height'] / s['limit']:.1f}x  ({s['height']} px, {s['pictures']} pictures, "
                  f"{s['clicks']} clicks)  {s['title'][:70] or '(untitled)'}")
        for s in slides:  # not failures, but worth a look: shrunk to fit, a wall of text, or nothing on it
            if s.get("fit", 1) < SHRUNK:
                print(f"  slide {s['i'] + 1:>3}  shrunk to {s['fit']:.0%}  {s['title'][:70] or '(untitled)'}")
            elif s["height"] <= s["limit"] * TOLERANCE and s["words"] > DENSE_WORDS:
                print(f"  slide {s['i'] + 1:>3}  dense ({s['words']} words)  {s['title'][:70] or '(untitled)'}")
            elif s["words"] <= 1 and not s["pictures"]:
                print(f"  slide {s['i'] + 1:>3}  empty")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
