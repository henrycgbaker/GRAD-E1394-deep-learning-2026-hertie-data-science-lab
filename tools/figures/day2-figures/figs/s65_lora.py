"""S6.5 · LoRA as a matrix equation, row-vector convention (x is 1 x k, h = xW):
W = W_0 + AB with A (k x r, tall and thin) and B (r x d, short and wide). Only A and B
are trained. Numbers for one 4096 x 4096 projection with r = 8.
Redraw of the widget 'LoRA trains two thin matrices beside a frozen W0' (which used the
paper's column form B A); this version matches the doc's row form W_0 + AB."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import Rectangle
from dlstyle import *

fig, ax = canvas(9.9, 4.0)
S, t = 2.2, 0.32          # big square side, thin side
y0 = 1.0                  # bottom of the squares
ymid = y0 + S / 2


def mat(x0, y0_, w, h, color=None, edge=GREY, lw=1.6, n=8):
    fc = tint(color, 0.25) if color else CELL
    ax.add_patch(Rectangle((x0, y0_), w, h, fc=fc, ec=color or edge, lw=lw, zorder=2))
    # faint cell texture
    for i in range(1, n):
        if w > t * 1.5:
            ax.plot([x0 + i * w / n] * 2, [y0_, y0_ + h], color=WHITE, lw=0.9, zorder=2.5)
        if h > t * 1.5:
            ax.plot([x0, x0 + w], [y0_ + i * h / n] * 2, color=WHITE, lw=0.9, zorder=2.5)


# W_0 (frozen)
xW = 0.4
mat(xW, y0, S, S)
label(ax, xW + S / 2, y0 + S + 0.35, r"$W_0$", size=BASE + 4)
label(ax, xW + S / 2, y0 - 0.25, r"$k \times d$", color=GREY, size=SMALL)
label(ax, xW + S / 2, y0 - 0.58, "frozen · 16.8M".replace("·", "$\\cdot$"), color=GREY, size=SMALL)

label(ax, xW + S + 0.45, ymid, r"$+$", size=BASE + 8)

# A (k x r): tall and thin
xA = xW + S + 0.9
mat(xA, y0, t, S, color=BLUE, lw=2.2)
label(ax, xA + t / 2, y0 + S + 0.35, r"$A$", size=BASE + 4, color=BLUE)
label(ax, xA + t / 2, y0 - 0.25, r"$k \times r$", color=GREY, size=SMALL)

# B (r x d): short and wide, top-aligned with A so the product reads as a block
xB = xA + t + 0.25
mat(xB, y0 + S - t, S, t, color=BLUE, lw=2.2)
label(ax, xB + S / 2, y0 + S + 0.35, r"$B$", size=BASE + 4, color=BLUE)
label(ax, xB + S / 2, y0 + S - t - 0.25, r"$r \times d$", color=GREY, size=SMALL)
label(ax, xB + S / 2, y0 + S - t - 0.58, r"starts at $0$", color=GREY, size=SMALL)
label(ax, (xA + xB + S) / 2, y0 - 0.58, r"trained $\cdot$ 65,536 at $r = 8$", color=BLUE,
      size=SMALL)

label(ax, xB + S + 0.45, ymid, r"$=$", size=BASE + 8)

# W (adapted)
xR = xB + S + 0.9
ax.add_patch(Rectangle((xR, y0), S, S, fc=WHITE, ec=INK, lw=2.6, zorder=2))
label(ax, xR + S / 2, ymid, r"$W_0 + AB$", size=BASE + 3)
label(ax, xR + S / 2, y0 + S + 0.35, r"$W$", size=BASE + 4)
label(ax, xR + S / 2, y0 - 0.25, r"$k \times d$", color=GREY, size=SMALL)
label(ax, xR + S / 2, y0 - 0.58, "same shape", color=GREY, size=SMALL)

save(fig, "s65_lora")
