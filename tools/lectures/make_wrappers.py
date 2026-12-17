"""Write one wrapper deck per lecture (slides + handout) from the day decks' block files.

Each lecture is what the course site schedules as one row; a wrapper sits at
lectures/<folder>/slides.qmd, the same depth as the day folders, so every relative path in
the included blocks still resolves. Edit LECTURES and re-run; `make lectures` renders them.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LECTURES = {
    "L01_intro-what-is-dl": ("Session 1 · Intro and what is deep learning?", 1, ["00_intro-and-outline", "01_what-is-deep-learning"]),
    "L02_engine-inference": ("Session 2 · The engine I: inference", 1, ["02_engine-inference"]),
    "L03_engine-training": ("Session 3 · The engine II: training", 1, ["03_engine-training"]),
    "L04_spatial-data-cnns": ("Session 4 · Spatial data and CNNs", 1, ["04_spatial-data-cnns"]),
    "L04b_residual-connections": ("Session 4 bonus · Residual connections", 1, ["04b_residual-connections"]),
    "L05_sequence-data-language-modelling": ("Session 5 · Sequence data and language modelling", 2, ["06_sequence-data-language-modelling"]),
    "L06_recurrence-rnns": ("Session 6 · Recurrence: RNNs", 2, ["07_recurrence-rnns"]),
    "L07_transformers-attention": ("Session 7 · Transformers I: attention", 2, ["08_attention"]),
    "L08_transformers-architecture": ("Session 8 · Transformers II: the architecture", 2, ["09_transformers"]),
}
DAYS = {
    1: ("01_day-1-foundations", "21 November 2026", "2026-11-21"),
    2: ("02_day-2-sequences-to-practice", "28 November 2026", "2026-11-28"),
}

FRONT = '''---
title: "{title}"
subtitle: "Deep Learning Workshop 2026 · Day {day}"
author: "Henry Baker · Hertie School Data Science Lab"
date: {day_iso}
date-format: "D MMMM YYYY"
engine: markdown
filters:
  - at: pre-ast
    path: ../../_theme/explanation.lua
format:
  revealjs:
    theme: ../../_theme/henry_baker.scss
    html-math-method:
      method: mathjax
      url: https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js
    include-in-header: ../../_theme/include.html
    transition: none
    background-transition: none
    self-contained: true
    slide-number: c/t
    auto-stretch: false   # as the day decks: a lone picture keeps its size
    progress: true
    footer: "Deep Learning Workshop 2026 · Day {day}"
    toc: false
    code-line-numbers: false
    highlight-style: ../../_theme/vscode-light.theme
    fig-dpi: 200
  html:
    output-file: handout.html
    html-math-method:
      method: mathjax
      url: https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js
    self-contained: true
    theme: [cosmo, ../../_theme/handout.scss]
    toc: true
    toc-depth: 2
    toc-location: left
    number-sections: false
    fig-dpi: 200
    include-in-header: ../../_theme/include.html
---

'''

if __name__ == "__main__":
    for folder, (title, day, blocks) in LECTURES.items():
        day_dir, day_long, day_iso = DAYS[day]
        out = ROOT / "lectures" / folder / "slides.qmd"
        out.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(f"{{{{< include ../{day_dir}/{b}.qmd >}}}}\n" for b in blocks)
        out.write_text(FRONT.format(title=title, day=day, day_long=day_long, day_iso=day_iso) + body)
        print(out.relative_to(ROOT))
