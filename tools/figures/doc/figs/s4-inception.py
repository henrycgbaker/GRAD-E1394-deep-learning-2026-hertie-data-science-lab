"""s4-inception: one Inception block (GoogLeNet). Four parallel branches on the same input:
1x1; 1x1 -> 3x3; 1x1 -> 5x5; 3x3 max-pool -> 1x1. Dashed 1x1 convs reduce channels before the
expensive 3x3 and 5x5. All branches keep height x width; outputs are concatenated along channels."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from s34_common import Canvas, box, rect, harrow, tint, BLUE, TEAL, OCHRE, PLUM, MUTED, EDGE, ARROW_DARK, OUT

c = Canvas(1900, 1040)
W, H = 330, 105
xs = [130, 570, 1010, 1450]
cols = [TEAL, PLUM, BLUE, OCHRE]
Y_IN, Y1, Y2, Y_CAT = 60, 300, 520, 790


def label(x, y, s, col=EDGE, fs=30):
    c.text(x + W / 2, y + H / 2, s, fs=fs, color=col, z=9)


box(c, 1900 / 2 - 230, Y_IN, 460, H, fc=tint(EDGE, 0.06), lw=3.2)
c.text(950, Y_IN + H / 2, r"$h^{(\ell-1)}$", fs=34, z=9)
for x, col in zip(xs, cols):
    harrow(c, (950, Y_IN + H + 4), (x + W / 2, Y1 - 8), color=ARROW_DARK, lw=3.2, head=24)
first = [r"$1\times1$", r"$1\times1$", r"$1\times1$", r"$3\times3\ \max$"]
second = [None, r"$3\times3$", r"$5\times5$", r"$1\times1$"]
for k, (x, col) in enumerate(zip(xs, cols)):
    reduce = k in (1, 2)
    box(c, x, Y1, W, H, fc="white" if reduce else tint(col, 0.25), ec=col, lw=3.4, ls=(0, (4, 2)) if reduce else "-")
    label(x, Y1, first[k])
    if second[k]:
        harrow(c, (x + W / 2, Y1 + H + 4), (x + W / 2, Y2 - 6), color=ARROW_DARK, lw=3.2, head=24)
        box(c, x, Y2, W, H, fc=tint(col, 0.25 if k == 3 else 0.55), ec=col, lw=3.4)
        label(x, Y2, second[k])
        y0 = Y2 + H
    else:
        y0 = Y1 + H
    harrow(c, (x + W / 2, y0 + 4), (x + W / 2, Y_CAT - 8), color=col, lw=3.6, head=26)
# concatenation: one segment per branch, width = that branch's channels
for k, (x, col) in enumerate(zip(xs, cols)):
    rect(c, x - 50 if k == 0 else xs[k] - (xs[k] - xs[k - 1] - W) / 2, Y_CAT,
         (xs[1] - xs[0]) if k in (1, 2) else (xs[1] - xs[0]) - (xs[1] - xs[0] - W) / 2 + 50,
         H, fc=tint(col, 0.4), ec=col, lw=2.6, z=2)
rect(c, xs[0] - 50, Y_CAT, xs[3] + W + 50 - (xs[0] - 50), H, fc="none", ec=EDGE, lw=3.4, z=4)
c.text(950, Y_CAT + H + 60, r"$\mathrm{concatenate\ along\ channels}$", fs=30, color=MUTED)
c.save("s4-inception", OUT)
