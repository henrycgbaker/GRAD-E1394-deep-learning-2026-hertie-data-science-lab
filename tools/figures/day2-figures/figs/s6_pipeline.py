"""S6 · The whole forward pass in four steps: tokenise, embed, N transformer blocks, head.
Writes the overview (s6_pipeline.png) and one 'where we are' locator per step
(s6_pipeline_step1.png ... s6_pipeline_step4.png): the current step in full colour,
the others faded. Colours: embedding X blue (layer-1 weights), blocks teal (attention),
head purple (output layer)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

IDS = ["101", "1996", "2704", "8976", "102"]


def draw(focus=None):
    fig, ax = canvas(13.0, 4.3)
    groups = {}

    def start():
        return (len(ax.patches), len(ax.texts), len(ax.lines))

    def end(key, s):
        groups[key] = (ax.patches[s[0]:], ax.texts[s[1]:], ax.lines[s[2]:])

    ay = 2.2  # arrow height

    def step_arrow(x0, x1, num, word):
        arrow(ax, (x0, ay), (x1, ay), color=INK if focus in (None, num) else GREY, lw=1.8)
        label(ax, (x0 + x1) / 2, ay + 0.3, str(num), size=BASE + 1, **BOLD)
        label(ax, (x0 + x1) / 2, ay - 0.3, word, color=GREY, size=SMALL + 1)

    # model boundary
    s = start()
    box(ax, 8.45, 2.05, 8.9, 3.55, edge=RULE, fill=PANEL, lw=1.4, ls=(0, (5, 4)), radius=0.15, z=0)
    label(ax, 12.85, 4.05, "inside the model (learned weights)", size=SMALL + 1, ha="right")
    label(ax, 0.15, 4.05, "before the model", color=GREY, size=SMALL + 1, ha="left")
    end("frame", s)

    # raw text
    s = start()
    label(ax, 1.05, 3.0, "text", color=GREY, size=SMALL + 1)
    box(ax, 1.05, 2.2, 1.75, 1.0, "``The minister\nresigned''", edge=INK, lw=2.0, size=BASE)
    end(0, s)

    # step 1: tokenise -> ids
    s = start()
    step_arrow(2.0, 2.75, 1, "tokenise")
    x0, y0, c = 2.85, 1.15, 0.42
    for r, t in enumerate(IDS):
        ax.add_patch(Rectangle((x0, y0 + (4 - r) * c), 0.9, c, fc=CELL, ec=WHITE, lw=1.5, zorder=2))
        label(ax, x0 + 0.45, y0 + (4 - r) * c + c / 2, t, size=SMALL + 1, zorder=3)
    label(ax, x0 + 0.45, y0 + 5 * c + 0.22, "ids", color=GREY, size=SMALL + 1)
    label(ax, x0 + 0.45, y0 - 0.45, "[CLS] the minister\nresigned [SEP]", color=GREY, size=SMALL,
          linespacing=1.3)
    end(1, s)

    # step 2: embed -> X
    s = start()
    step_arrow(3.85, 4.6, 2, "embed")
    rng = np.random.default_rng(3)
    vals = rng.uniform(0.15, 0.75, (5, 6))
    for i in range(5):
        for j in range(6):
            ax.add_patch(Rectangle((4.75 + j * 0.36, y0 + (4 - i) * c), 0.36, c,
                                   fc=tint(BLUE, vals[i, j]), ec=WHITE, lw=1.0, zorder=2))
    ax.add_patch(Rectangle((4.75, y0), 6 * 0.36, 5 * c, fc="none", ec=BLUE, lw=2.0, zorder=3))
    label(ax, 4.75 + 1.08, y0 + 5 * c + 0.25, r"$X$", size=BASE + 3)
    label(ax, 4.75 + 1.08, y0 - 0.25, r"$n \times d$", color=GREY, size=SMALL + 1)
    label(ax, 4.75 + 1.08, y0 - 0.6, "one row of $E$ per id", color=GREY, size=SMALL)
    end(2, s)

    # step 3: body
    s = start()
    step_arrow(7.05, 7.8, 3, "body")
    for k, (dx, dy) in enumerate([(0.24, 0.24), (0.12, 0.12), (0.0, 0.0)]):
        box(ax, 8.95 + dx, 2.2 + dy, 1.95, 1.05, edge=TEAL, fill=tint(TEAL, 0.10 + 0.05 * k),
            lw=2.0 if k == 2 else 1.4, z=2 + k)
    label(ax, 8.95, 2.2, "transformer\nblock", size=BASE + 1, zorder=6, linespacing=1.2)
    label(ax, 9.05, 1.12, r"$\times N$", color=TEAL, size=BASE + 3)
    label(ax, 9.05, 0.72, r"$n \times d$ in, $n \times d$ out", color=GREY, size=SMALL)
    end(3, s)

    # step 4: head
    s = start()
    step_arrow(10.3, 11.05, 4, "head")
    accent_box(ax, 11.95, 2.2, 1.6, 1.0, "linear\n+ softmax", color=PURPLE, size=BASE + 1,
               linespacing=1.2)
    label(ax, 11.95, 1.05, "a class, or\nthe next token", color=GREY, size=SMALL, linespacing=1.3)
    end(4, s)

    if focus is not None:
        for key, (ps, ts, ls) in groups.items():
            if key in ("frame", 0) or key == focus:
                continue
            for a in list(ps) + list(ts) + list(ls):
                a.set_alpha(0.16)
    return fig


save(draw(), "s6_pipeline")
for k in (1, 2, 3, 4):
    save(draw(k), f"s6_pipeline_step{k}")
