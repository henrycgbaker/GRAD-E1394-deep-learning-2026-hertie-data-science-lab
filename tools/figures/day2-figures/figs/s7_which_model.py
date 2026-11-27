"""S7 · Which model to try first, by data type. A decision tree: tabular data ends in
gradient boosting (accent: the default), unstructured data in a pretrained deep model,
sequences split on whether the signal sits in the covariates or in the shape."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import Polygon
from dlstyle import *

fig, ax = canvas(10.4, 5.6)

def diamond(cx, cy, hw, hh, text, size=BASE):
    ax.add_patch(Polygon([(cx - hw, cy), (cx, cy + hh), (cx + hw, cy), (cx, cy - hh)],
                         closed=True, fc=WHITE, ec="#a0a0a0", lw=1.8, zorder=2))
    label(ax, cx, cy, text, size=size, zorder=3)

def elbow(x0, y0, x1, y1, ybus):
    """Grey connector: down from (x0, y0) to the bus, across, down to (x1, y1)."""
    line(ax, [x0, x0, x1], [y0, ybus, ybus], color=GREY, lw=1.6)
    arrow(ax, (x1, ybus), (x1, y1), color=GREY, lw=1.6)

# root
box(ax, 5.2, 5.15, 3.8, 0.55, "What do your data look like?", edge=INK, lw=2.4, size=BASE + 1)

# level 1
xT, xU, xS = 2.15, 5.2, 8.25
yD = 3.35
for x, top in ((xT, yD + 0.5), (xU, yD + 0.38), (xS, yD + 0.5)):
    elbow(5.2, 4.87, x, top, 4.45)
label(ax, xT + 0.1, 4.12, "tabular", color=GREY, size=SMALL + 1, ha="left")
label(ax, xU + 0.1, 4.12, "images, audio, text, video", color=GREY, size=SMALL + 1, ha="left")
label(ax, xS + 0.1, 4.12, "sequences, time series", color=GREY, size=SMALL + 1, ha="left")

diamond(xT, yD, 1.15, 0.5, r"how large is $n$?")
box(ax, xU, yD, 2.3, 0.75, "Deep Learning via a\npretrained model", edge=INK, lw=2.6,
    size=BASE, linespacing=1.3)
diamond(xS, yD, 1.45, 0.5, "signal in covariates\nor in shape?", size=SMALL + 1)

# level 2
yL = 0.85
W, H = 1.95, 0.95
leaves = [
    (1.1, xT, r"$n \lesssim 50{,}000$", "gradient boosting\n(XGBoost)", True),
    (3.2, xT, r"$n$ large, many" + "\ninteractions", "boosting first;\nMLP only if it wins", True),
    (7.2, xS, "covariates", "boosting on\nlag features", True),
    (9.3, xS, "shape", "pretrained\nsequence model", False),
]
for x, parent, edge_txt, text, main in leaves:
    elbow(parent, yD - 0.5, x, yL + H / 2, 2.35)
    label(ax, x + 0.1, 2.0, edge_txt, color=GREY, size=SMALL, ha="left", va="top",
          linespacing=1.25)
    if main:
        accent_box(ax, x, yL, W, H, text, color=BLUE, size=BASE, linespacing=1.3)
    else:
        box(ax, x, yL, W, H, text, edge=INK, lw=2.0, size=BASE, linespacing=1.3)

save(fig, "s7_which_model")
