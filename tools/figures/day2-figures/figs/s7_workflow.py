"""S7 · The thesis workflow: four stages in a fixed order, baseline first (accent).
The comparison has two outcomes, and both are findings."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.2, 4.3)

W, H, y = 2.45, 2.0, 2.95
xs = [1.35, 4.15, 6.95, 9.75]
stages = [
    ("1  Baseline", ["XGBoost or logistic", "regression", "tf-idf + linear (text)", "a zero-shot LLM call"]),
    ("2  The DL model", ["pretrained backbone", "+ small head,", "or a fine-tune,", "tuned honestly"]),
    ("3  The comparison", ["same splits", "same metric", "several seeds", "intervals"]),
    ("4  The story", ["why the winner wins", "what it cost"]),
]
for i, (x, (title, lines)) in enumerate(zip(xs, stages)):
    if i == 0:
        accent_box(ax, x, y, W, H, color=BLUE, lw=2.6)
    else:
        box(ax, x, y, W, H, edge=INK, lw=2.2)
    label(ax, x - W / 2 + 0.2, y + H / 2 - 0.32, title, ha="left", size=BASE + 1, **BOLD)
    for k, s in enumerate(lines):
        label(ax, x - W / 2 + 0.2, y + H / 2 - 0.78 - 0.3 * k, s, ha="left",
              color=GREY, size=SMALL + 0.5)
    if i < 3:
        arrow(ax, (x + W / 2, y), (xs[i + 1] - W / 2, y), color=GREY, lw=1.8)

# the comparison splits into two outcomes
yb = 1.45
xo1, xo2 = 2.35, 7.55
line(ax, [xs[2], xs[2]], [y - H / 2, yb], color=GREY, lw=1.6)
line(ax, [xo1, xo2], [yb, yb], color=GREY, lw=1.6)
for xo in (xo1, xo2):
    arrow(ax, (xo, yb), (xo, 0.92), color=GREY, lw=1.6)
box(ax, xo1, 0.58, 3.5, 0.62, r"baseline wins $\rightarrow$ a finding", edge="#a0a0a0", fill=PANEL,
    radius=0.3, size=BASE)
box(ax, xo2, 0.58, 6.1, 0.62, r"DL wins by 0.4 points $\rightarrow$ also a finding, and a cheaper model",
    edge="#a0a0a0", fill=PANEL, radius=0.3, size=BASE)

save(fig, "s7_workflow")
