"""S7 · Split by the unit your claim is about. Left: a random split by row (speech) puts
the same speaker in train and test, a leak. Right: a split by speaker keeps each speaker
on one side. One small box = one speech; colour = speaker."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import FancyBboxPatch
from dlstyle import *

SPK = {"A": BLUE, "B": TEAL, "C": PURPLE, "D": TERRA}
fig, ax = canvas(10.6, 4.9)

def speech(x, y, s, w=0.62, h=0.34):
    c = SPK[s]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                 boxstyle="round,pad=0,rounding_size=0.05", fc=tint(c, 0.45), ec=c,
                 lw=1.6, zorder=3))

def panel(x0, title, train, test, verdict, vcol):
    box(ax, x0 + 2.45, 2.55, 4.9, 3.75, edge=RULE, fill=WHITE, lw=1.4)
    label(ax, x0 + 2.45, 4.05, title, size=BASE + 1, **BOLD)
    # train and test regions
    box(ax, x0 + 1.6, 2.45, 2.75, 2.05, edge="#a0a0a0", fill=PANEL, lw=1.2)
    box(ax, x0 + 3.9, 2.45, 1.25, 2.05, edge="#a0a0a0", fill=PANEL, lw=1.2)
    label(ax, x0 + 1.6, 3.22, "train", color=GREY, size=SMALL + 1)
    label(ax, x0 + 3.9, 3.22, "test", color=GREY, size=SMALL + 1)
    ys = [2.75, 2.3, 1.85]
    for i, row in enumerate(train):
        for j, s in enumerate(row):
            speech(x0 + 0.75 + 0.85 * j, ys[i], s)
    for i, s in enumerate(test):
        speech(x0 + 3.9, ys[i], s)
    label(ax, x0 + 2.45, 1.0, verdict, color=vcol, size=BASE)

panel(0.2, "random split by speech",
      [["A", "B", "C"], ["D", "A", "B"], ["C", "A", "D"]], ["A", "C", "B"],
      r"same speaker in train and test $\rightarrow$ leak", RED)
panel(5.5, "split by speaker",
      [["A", "A", "A"], ["B", "B", "B"], ["C", "C", "C"]], ["D", "D", "D"],
      "each speaker on one side only", SAGE)

# key
x = 0.35
for s, c in SPK.items():
    speech(x + 0.2, 0.25, s, w=0.4, h=0.24)
    label(ax, x + 0.5, 0.25, f"speaker {s}", color=GREY, size=SMALL, ha="left")
    x += 1.65
label(ax, 10.45, 0.25, "one box = one speech", color=GREY, size=SMALL, ha="right")

save(fig, "s7_split_by_speaker")
