"""S5 · What you can ask of a sequence. Top: three supervised outputs (one label per
sequence, one value per step, the next value); the two Deep Learning is most often used
for are highlighted (BLUE). Bottom: four tasks with no target, and the two ways they
are usually done (DL indirectly via a trained encoder, or classical distances)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}
DOT = r" $\cdot$ "
fig, ax = canvas(11.2, 6.6)

pw, ph, py = 3.4, 3.0, 4.9      # panel width/height/centre-y
xs = [1.95, 5.6, 9.25]
titles = ["classification", "one value per step", "forecasting"]
examples = ["the topic of a speech", "tagging each word", "tomorrow's electricity load"]
hl = [True, False, True]
tok_dx = [-1.05, -0.35, 0.35, 1.05]
ty, oy = 5.5, 4.45

for k, (cx, t, e, h) in enumerate(zip(xs, titles, examples, hl)):
    if h:
        accent_box(ax, cx, py, pw, ph, color=BLUE, radius=0.12, z=0)
        ax.text(cx, py + ph / 2 - 0.35, t, ha="center", va="center", fontsize=BASE + 1,
                color=BLUE, **BOLD)
    else:
        box(ax, cx, py, pw, ph, edge=RULE, fill=WHITE, radius=0.12, z=0)
        ax.text(cx, py + ph / 2 - 0.35, t, ha="center", va="center", fontsize=BASE + 1,
                color=GREY, **BOLD)
    for j, dx in enumerate(tok_dx):
        box(ax, cx + dx, ty, 0.52, 0.42, rf"$x_{j + 1}$", edge=INK, lw=1.4, size=BASE)
    if k == 1:
        for j, dx in enumerate(tok_dx):
            arrow(ax, (cx + dx, ty - 0.22), (cx + dx, oy + 0.22), color=GREY, lw=1.4, head=10)
            box(ax, cx + dx, oy, 0.52, 0.42, rf"$\hat{{y}}_{j + 1}$", edge=INK, lw=1.4)
    else:
        for dx in tok_dx:
            arrow(ax, (cx + dx, ty - 0.22), (cx + dx * 0.35, oy + 0.22), color=GREY,
                  lw=1.4, head=10)
        if k == 0:
            box(ax, cx, oy, 1.9, 0.44, r"one label $\hat{y}$", edge=INK, lw=1.8)
        else:
            box(ax, cx, oy, 1.9, 0.44, r"next value $\hat{x}_5$", edge=INK, lw=1.8,
                ls=(0, (4, 2.5)))
    ax.text(cx, 3.6 - 0.05, "", ha="center")
    label(ax, cx, py - ph / 2 + 0.3, e, color=GREY, size=SMALL, **ITAL)

# ---- no target ----
box(ax, 5.6, 1.55, 10.7, 2.7, edge=RULE, fill=PANEL, radius=0.12, z=0)
ax.text(0.45, 2.6, "no target, so no loss to train on", ha="left", va="center",
        fontsize=BASE + 1, color=GREY, **BOLD)
chips = ["clustering", "pattern matching", "anomaly detection", "motif detection"]
cw = [1.6, 2.15, 2.25, 2.0]
x = 0.45
for c, w in zip(chips, cw):
    box(ax, x + w / 2, 2.0, w, 0.42, c, edge=GREY, fill=WHITE, lw=1.2, radius=0.2,
        size=SMALL + 1)
    x += w + 0.25
box(ax, 3.0, 0.85, 5.1, 0.85, edge=RULE, fill=WHITE, radius=0.08, z=1)
ax.text(0.65, 1.07, "DL, indirectly", ha="left", va="center", fontsize=BASE, **BOLD)
ax.text(0.65, 0.68, r"train an encoder $\rightarrow$ k-means" + DOT + "neighbours" + DOT
        + "threshold", ha="left", va="center", fontsize=SMALL)
box(ax, 8.25, 0.85, 5.1, 0.85, edge=RULE, fill=WHITE, radius=0.08, z=1)
ax.text(5.9, 1.07, "classical methods", ha="left", va="center", fontsize=BASE, **BOLD)
ax.text(5.9, 0.68, "DTW" + DOT + "matrix profile: no training, no labels", ha="left",
        va="center", fontsize=SMALL)

save(fig, "s5_sequence_tasks")
