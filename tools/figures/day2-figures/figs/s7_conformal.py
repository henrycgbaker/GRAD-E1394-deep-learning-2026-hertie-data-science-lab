"""S7 · Split conformal prediction wraps any model: score a held-out calibration set,
take the (1 - alpha) quantile as the threshold q-hat, and keep every label of a new input
whose score is under it. The size of the prediction set C(x) reads out uncertainty."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import FancyBboxPatch
from dlstyle import *

fig, ax = canvas(10.6, 5.0)
W, H = 3.05, 1.05
xs = [1.75, 5.3, 8.85]
yA, yB = 4.15, 2.35
steps = [
    ("1  trained model", ["any model, as a black box"]),
    ("2  calibration set", ["labelled; not used for", "training or testing"]),
    ("3  score each example", [r"$s = 1 - \hat{p}_{\mathrm{true\ label}}(x)$"]),
    (r"4  threshold $\hat{q}$", [r"the $(1-\alpha)$ quantile of the scores", r"$\alpha = 0.1 \rightarrow 90\%$"]),
    ("5  new input", ["keep every label", r"with $s(x, k) \leq \hat{q}$"]),
    (r"6  prediction set $C(x)$", ["the labels kept"]),
]
pos = [(xs[0], yA), (xs[1], yA), (xs[2], yA), (xs[0], yB), (xs[1], yB), (xs[2], yB)]
for i, ((title, lines), (x, y)) in enumerate(zip(steps, pos)):
    if i == 5:
        accent_box(ax, x, y, W, H, color=BLUE, lw=2.6)
    else:
        box(ax, x, y, W, H, edge=INK, lw=2.0)
    tx = x - W / 2 + 0.18
    label(ax, tx, y + H / 2 - 0.27, title, ha="left", size=BASE, **BOLD)
    for k, s in enumerate(lines):
        label(ax, tx, y + H / 2 - 0.62 - 0.27 * k, s, ha="left", color=GREY, size=SMALL)

for r, y in ((0, yA), (1, yB)):
    for j in range(2):
        arrow(ax, (xs[j] + W / 2, y), (xs[j + 1] - W / 2, y), color=GREY, lw=1.7)
# row 1 -> row 2
line(ax, [xs[2], xs[2], xs[0]], [yA - H / 2, 3.25, 3.25], color=GREY, lw=1.7)
arrow(ax, (xs[0], 3.25), (xs[0], yB + H / 2), color=GREY, lw=1.7)

# two example sets
yE = 0.6
line(ax, [xs[2], xs[2]], [yB - H / 2, 1.25], color=GREY, lw=1.6)
line(ax, [5.1, 8.85], [1.25, 1.25], color=GREY, lw=1.6)
for x in (5.1, 8.85):
    arrow(ax, (x, 1.25), (x, yE + 0.27), color=GREY, lw=1.6)

def chip(x, y):
    ax.add_patch(FancyBboxPatch((x - 0.11, y - 0.11), 0.22, 0.22,
                 boxstyle="round,pad=0,rounding_size=0.03", fc=tint(BLUE, 0.4), ec=BLUE,
                 lw=1.3, zorder=4))

box(ax, 5.1, yE, 3.3, 0.52, edge="#a0a0a0", fill=PANEL, radius=0.26)
chip(3.7, yE)
label(ax, 3.95, yE, "one label: the model is sure", ha="left", size=SMALL + 0.5)
box(ax, 8.85, yE, 3.3, 0.52, edge="#a0a0a0", fill=PANEL, radius=0.26)
for k in range(3):
    chip(7.6 + 0.3 * k, yE)
label(ax, 8.45, yE, "several: it is not", ha="left", size=SMALL + 0.5)

save(fig, "s7_conformal")
