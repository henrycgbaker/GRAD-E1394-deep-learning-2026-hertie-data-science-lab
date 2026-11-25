"""S6.5 · LoRA forward pass, row-vector convention: h = x W_0 + (alpha/r) x A B.
The frozen path (grey) and the trained low-rank side path (blue) read the same input
row x (1 x k), and their outputs (both 1 x d) are added. The bottleneck has width r."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import Polygon
from dlstyle import *

fig, ax = canvas(7.4, 6.6)
cx_main, cx_side = 2.3, 5.3
yx, yh = 0.45, 6.25
ysum = 5.3

label(ax, cx_main, yx, r"$\mathbf{x}\ \ (1 \times k)$", size=BASE + 4)
label(ax, cx_main, yh, r"$\mathbf{h}\ \ (1 \times d)$", size=BASE + 4)

# split
ysplit = 1.15
arrow(ax, (cx_main, yx + 0.28), (cx_main, ysplit), color=GREY, style="-")
dot(ax, cx_main, ysplit, color=GREY, r=0.06)
line(ax, [cx_main, cx_side, cx_side], [ysplit, ysplit, 1.55], color=GREY)

# frozen W0
arrow(ax, (cx_main, ysplit), (cx_main, 2.0), color=GREY)
box(ax, cx_main, 3.05, 2.2, 2.1, "", edge=GREY, fill=CELL, lw=1.8)
label(ax, cx_main, 3.25, r"$W_0$", size=BASE + 6)
label(ax, cx_main, 2.75, r"$k \times d$, frozen", color=GREY, size=SMALL)
arrow(ax, (cx_main, 4.1), (cx_main, ysum - 0.2), color=GREY)

# side path: A narrows to r, B widens back to d
wide, narrow = 1.9, 0.5
yA0, yA1, yB0, yB1 = 1.55, 2.85, 3.15, 4.45
ax.add_patch(Polygon([(cx_side - wide / 2, yA0), (cx_side + wide / 2, yA0),
                      (cx_side + narrow / 2, yA1), (cx_side - narrow / 2, yA1)],
                     closed=True, fc=tint(BLUE, 0.18), ec=BLUE, lw=2.2, zorder=2))
ax.add_patch(Polygon([(cx_side - narrow / 2, yB0), (cx_side + narrow / 2, yB0),
                      (cx_side + wide / 2, yB1), (cx_side - wide / 2, yB1)],
                     closed=True, fc=tint(BLUE, 0.18), ec=BLUE, lw=2.2, zorder=2))
label(ax, cx_side, 2.05, r"$A$", size=BASE + 4, color=BLUE)
label(ax, cx_side, 3.95, r"$B$", size=BASE + 4, color=BLUE)
label(ax, cx_side + 1.15, 2.05, r"$k \times r$", color=GREY, size=SMALL, ha="left")
label(ax, cx_side + 1.15, 3.95, r"$r \times d$", color=GREY, size=SMALL, ha="left")
line(ax, [cx_side, cx_side], [yA1, yB0], color=BLUE, lw=2.2)
label(ax, cx_side + 0.45, 3.0, r"width $r$", color=BLUE, size=SMALL, ha="left")

line(ax, [cx_side, cx_side], [yB1, ysum], color=BLUE, lw=2.2)
arrow(ax, (cx_side, ysum), (cx_main + 0.2, ysum), color=BLUE, lw=2.2)
label(ax, (cx_main + cx_side) / 2 + 0.2, ysum + 0.25, r"$\times\ \alpha / r$", color=BLUE,
      size=SMALL)

node(ax, cx_main, ysum, 0.2, r"$+$", lw=3.0, size=BASE + 4)
arrow(ax, (cx_main, ysum + 0.2), (cx_main, yh - 0.3), color=GREY)

save(fig, "s65_lora_forward")
