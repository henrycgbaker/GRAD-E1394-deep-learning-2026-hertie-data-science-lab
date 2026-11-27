"""S6 · Padding: to stack texts into one tensor X, every text is padded to the same n.
Each text is an n x d matrix (one row per token): a 40-token text gets 88 padding rows
(grey, masked out), a 128-token text none, and all b = 32 texts stack into X (b x n x d).
Generic dimensions first, BERT-base numbers second."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.5, 4.6)
y0, H, W = 0.8, 2.8, 2.0
per = H / 128


def text_matrix(x, real, name, sub):
    ax.add_patch(Rectangle((x, y0 + H - real * per), W, real * per, fc=tint(BLUE, 0.28), ec="none",
                           zorder=2))
    if real < 128:
        ax.add_patch(Rectangle((x, y0), W, H - real * per, fc=CELL, ec="none", hatch="///",
                               zorder=2))
        ax.patches[-1].set_edgecolor(RULE)
    ax.add_patch(Rectangle((x, y0), W, H, fc="none", ec=INK, lw=1.6, zorder=3))
    label(ax, x + W / 2, y0 + H + 0.62, name, size=BASE + 2)
    label(ax, x + W / 2, y0 + H + 0.28, sub, color=BLUE, size=SMALL + 1)
    label(ax, x + W / 2, y0 + H - real * per / 2, f"{real} tokens", size=SMALL + 1, zorder=4)
    if real < 128:
        label(ax, x + W / 2, y0 + (H - real * per) / 2, f"{128 - real} padding", color=GREY,
              size=SMALL + 1, zorder=4,
              bbox=dict(fc=CELL, ec="none", pad=1.5))
    label(ax, x + W / 2, y0 - 0.28, r"$n \times d$", color=GREY, size=SMALL + 1)
    label(ax, x + W / 2, y0 - 0.58, r"$128 \times 768$", color=GREY, size=SMALL)


text_matrix(0.6, 40, r"$X_1$", "text 1")
text_matrix(3.2, 128, r"$X_2$", "text 2")
label(ax, 5.95, y0 + H / 2, r"$\cdots$", color=GREY, size=BASE + 4)
arrow(ax, (6.4, y0 + H / 2), (7.2, y0 + H / 2), color=GREY)
label(ax, 6.8, y0 + H / 2 + 0.3, "stack", color=GREY, size=SMALL)

# the stacked tensor (oblique box)
bx, by, bw, bh, dx, dy = 7.7, 0.8, 1.6, 2.4, 0.9, 0.55
front = [(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)]
from matplotlib.patches import Polygon
ax.add_patch(Polygon([(bx, by + bh), (bx + dx, by + bh + dy), (bx + bw + dx, by + bh + dy),
                      (bx + bw, by + bh)], closed=True, fc=tint(BLUE, 0.18), ec=BLUE, lw=1.8, zorder=2))
ax.add_patch(Polygon([(bx + bw, by), (bx + bw + dx, by + dy), (bx + bw + dx, by + bh + dy),
                      (bx + bw, by + bh)], closed=True, fc=tint(BLUE, 0.26), ec=BLUE, lw=1.8, zorder=2))
ax.add_patch(Polygon(front, closed=True, fc=tint(BLUE, 0.12), ec=BLUE, lw=2.2, zorder=3))
label(ax, bx + (bw + dx) / 2, y0 + H + 0.62, r"$X$", size=BASE + 2)
label(ax, bx + (bw + dx) / 2, y0 + H + 0.28, "the batch", color=BLUE, size=SMALL + 1)
label(ax, bx - 0.12, by + bh / 2, r"$n$", color=GREY, size=SMALL + 1, ha="right")
label(ax, bx + bw / 2, by - 0.28, r"$d$", color=GREY, size=SMALL + 1)
label(ax, bx + bw + dx / 2 + 0.22, by + dy / 2 - 0.08, r"$b$", color=GREY, size=SMALL + 1, ha="left")
label(ax, bx + (bw + dx) / 2, by - 0.62, r"$b \times n \times d\;=\;32 \times 128 \times 768$",
      color=GREY, size=SMALL)

save(fig, "s6_padding")
