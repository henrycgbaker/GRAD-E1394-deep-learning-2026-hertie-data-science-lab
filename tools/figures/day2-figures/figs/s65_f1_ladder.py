"""S6.5 · The accuracy ladder (illustrative numbers, not measurements): macro-F1 on a
held-out set for zero-shot, few-shot, few-shot + structured output and a LoRA
fine-tune, against human-human agreement as the ceiling. Redraw of the two ladder
PNGs (the original and its 'code version'), keeping the original's numbers and its
grey human-human bar."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

names = ["zero-shot\nprompt", "few-shot\n(5 examples)", "few-shot +\nstructured output",
         "LoRA fine-tune\n" + r"($\approx$2k labels)", "human–human\nagreement".replace("–", "-")]
vals = [0.58, 0.71, 0.74, 0.86, 0.90]
cols = [RULE, RULE, RULE, BLUE, PANEL]
edges = [RULE, RULE, RULE, BLUE, GREY]

fig, ax = plt.subplots(figsize=(8.6, 4.2))
x = np.arange(len(vals))
ax.bar(x, vals, width=0.62, color=cols, edgecolor=edges, linewidth=1.4, zorder=2)
for xi, (v, c) in enumerate(zip(vals, cols)):
    if c == BLUE:   # inside the bar, so it does not sit on the ceiling line
        ax.text(xi, v - 0.015, f"{v:.2f}", ha="center", va="top", fontsize=BASE, color=WHITE)
    else:
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=BASE, color=GREY)
ax.axhline(0.90, color=GREY, lw=1.4, ls=(0, (5, 4)), zorder=1)
ax.text(-0.5, 0.908, "ceiling: human agreement", ha="left", va="bottom", fontsize=SMALL,
        color=GREY)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=SMALL + 1)
ax.set_ylim(0.4, 1.0)
ax.set_xlim(-0.55, len(vals) - 0.45)
ax.set_yticks([0.4, 0.6, 0.8, 1.0])
arrow_axes(ax, ylabel=r"macro-F$_1$ on the held-out set")
ax.tick_params(axis="x", length=0)
ax.set_title("illustrative numbers", fontsize=SMALL, color=GREY, loc="right")
save(fig, "s65_f1_ladder")
