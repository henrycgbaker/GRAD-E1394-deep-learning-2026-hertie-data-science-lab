"""S6 · The same four-step pipeline with a batch: every stage gains a leading dimension b.
The b texts are stacked before the model (b x n ids, padded, plus a mask); inside, X is
b x n x d, each block maps b x n x d to b x n x d, and the head gives one output per text.
Layout matches s6_pipeline.py; the stacked shadows show the b copies."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

IDS = ["101", "1996", "2704", "8976", "102"]
fig, ax = canvas(13.0, 4.5)
ay = 2.2


def step_arrow(x0, x1, num, word):
    arrow(ax, (x0, ay), (x1, ay), color=INK, lw=1.8)
    label(ax, (x0 + x1) / 2, ay + 0.3, str(num), size=BASE + 1, **BOLD)
    label(ax, (x0 + x1) / 2, ay - 0.3, word, color=GREY, size=SMALL + 1)


box(ax, 8.45, 2.12, 8.9, 3.75, edge=RULE, fill=PANEL, lw=1.4, ls=(0, (5, 4)), radius=0.15, z=0)
label(ax, 12.85, 4.27, "inside the model (learned weights)", size=SMALL + 1, ha="right")
label(ax, 0.15, 4.27, "before the model", color=GREY, size=SMALL + 1, ha="left")

# b texts
for k in (2, 1):
    box(ax, 0.98 + 0.12 * k, 2.2 + 0.12 * k, 1.6, 1.0, edge=GREY, fill=WHITE, lw=1.2, z=1 + (2 - k))
box(ax, 0.98, 2.2, 1.6, 1.0, "``The minister\nresigned''", edge=INK, lw=2.0, size=BASE, z=4)
label(ax, 0.98, 1.15, r"$b$ texts", size=SMALL + 1)

# ids: b x n
step_arrow(2.1, 2.75, 1, "tokenise")
x0, y0, c = 2.85, 1.15, 0.42
for k in (2, 1):
    ax.add_patch(Rectangle((x0 + 0.09 * k, y0 + 0.09 * k), 0.9, 5 * c, fc=WHITE, ec=GREY, lw=1.0,
                           zorder=1 + (2 - k)))
for r, t in enumerate(IDS):
    ax.add_patch(Rectangle((x0, y0 + (4 - r) * c), 0.9, c, fc=CELL, ec=WHITE, lw=1.5, zorder=4))
    label(ax, x0 + 0.45, y0 + (4 - r) * c + c / 2, t, size=SMALL + 1, zorder=5)
label(ax, x0 + 0.45, y0 - 0.3, r"ids $\;b \times n$", size=SMALL + 1)
label(ax, x0 + 0.45, y0 - 0.62, "padded + mask", color=GREY, size=SMALL)

# X: b x n x d
step_arrow(4.0, 4.6, 2, "embed")
rng = np.random.default_rng(3)
vals = rng.uniform(0.15, 0.75, (5, 6))
for k in (2, 1):
    ax.add_patch(Rectangle((4.75 + 0.14 * k, y0 + 0.14 * k), 6 * 0.36, 5 * c, fc=tint(BLUE, 0.12),
                           ec=BLUE, lw=1.0, alpha=0.9, zorder=1 + (2 - k)))
for i in range(5):
    for j in range(6):
        ax.add_patch(Rectangle((4.75 + j * 0.36, y0 + (4 - i) * c), 0.36, c,
                               fc=tint(BLUE, vals[i, j]), ec=WHITE, lw=1.0, zorder=4))
ax.add_patch(Rectangle((4.75, y0), 6 * 0.36, 5 * c, fc="none", ec=BLUE, lw=2.0, zorder=5))
label(ax, 4.75 + 1.08, y0 + 5 * c + 0.55, r"$X$", size=BASE + 3)
label(ax, 4.75 + 1.08, y0 - 0.3, r"$b \times n \times d$", size=SMALL + 1)
label(ax, 4.75 + 1.08, y0 - 0.62, r"one $n \times d$ matrix per text", color=GREY, size=SMALL)

# body
step_arrow(7.3, 7.85, 3, "body")
for k, (dx, dy) in enumerate([(0.24, 0.24), (0.12, 0.12), (0.0, 0.0)]):
    box(ax, 8.95 + dx, 2.2 + dy, 1.95, 1.05, edge=TEAL, fill=tint(TEAL, 0.10 + 0.05 * k),
        lw=2.0 if k == 2 else 1.4, z=2 + k)
label(ax, 8.95, 2.2, "transformer\nblock", size=BASE + 1, zorder=6, linespacing=1.2)
label(ax, 9.05, 1.12, r"$\times N$", color=TEAL, size=BASE + 3)
label(ax, 9.05, 0.72, r"$b \times n \times d$ in and out", size=SMALL + 1)

# head
step_arrow(10.3, 11.05, 4, "head")
accent_box(ax, 11.95, 2.2, 1.6, 1.0, "linear\n+ softmax", color=PURPLE, size=BASE + 1,
           linespacing=1.2)
label(ax, 11.95, 1.12, r"$b$ outputs", size=SMALL + 1)
label(ax, 11.95, 0.8, "one per text", color=GREY, size=SMALL)

save(fig, "s6_batch_pipeline")
