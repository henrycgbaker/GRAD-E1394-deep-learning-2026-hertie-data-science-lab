"""s4-conv-units: the convolution half of s4-dense-vs-local as its own figure, mirroring s4-dense-units.
  1  one conv unit: a 3 x 3 window of the 6 x 6 patch, 9 weights
  2  a second unit: the window moved, the SAME 9 weights (same nine blues in the same order)
  3  a layer: one unit per window position (4 x 4 = 16), still 9 weights; the units form the feature map
Kernel weights in blue (one hue, shade = weight value), windows outlined in gold."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.patches import Circle
from s34_common import Canvas, grid, grey_cells, rect, tint, BLUE, OCHRE, MUTED, TEXT, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0
P = G[18:24, 20:26]
fx, _ = grey_cells(P, 0, 1)
n, CELL = 6, 56
SH = [tint(BLUE, t) for t in np.linspace(0.3, 1.0, 9)]


def unit(c, x, y, r=36):
    c.ax.add_patch(Circle((x, y), r, fc="white", ec=TEXT, lw=4.5, zorder=8))


def window(c, x0, y0, wi, wj, ux, uy, lw=2.2):
    rect(c, x0 + wj * CELL, y0 + wi * CELL, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=4, z=7)
    for p in range(3):
        for q in range(3):
            px, py = x0 + (wj + q + .5) * CELL, y0 + (wi + p + .5) * CELL
            c.ax.plot([px, ux], [py, uy], color=SH[3 * p + q], lw=lw, zorder=6)


def labels(c, x, ytop, ybot, title, sym, dims):
    c.text(x, ytop - 60, T(title), fs=30)
    c.text(x, ybot + 60, sym, fs=34)
    c.text(x, ybot + 120, dims, fs=23, color=MUTED)


c = Canvas(3300, 760)
Y0, PW = 170, 1100
for k in range(3):
    x0 = 70 + k * PW
    grid(c, x0, Y0, P, CELL, fcs=fx, show=False)
    ux = x0 + 6 * CELL + 520
    mid = Y0 + 3 * CELL
    if k == 0:
        window(c, x0, Y0, 0, 0, ux, mid)
        unit(c, ux, mid)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "one unit", r"$h_{11}$", T("9 weights"))
    elif k == 1:
        window(c, x0, Y0, 0, 0, ux, mid - 90)
        unit(c, ux, mid - 90)
        window(c, x0, Y0, 2, 3, ux, mid + 90)
        unit(c, ux, mid + 90)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "a second unit", r"$h_{11},\ h_{34}$", T("the same 9 weights"))
    else:
        ys = np.linspace(Y0 + 10, Y0 + 6 * CELL - 10, 5)
        wins = [(0, 0), (1, 2), (2, 1), None, (3, 3)]
        for w, uy in zip(wins, ys):
            if w is None:
                c.text(ux, uy - 4, r"$\vdots$", fs=34)
                continue
            window(c, x0, Y0, w[0], w[1], ux, uy, lw=1.6)
            unit(c, ux, uy, r=26)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "a unit at every position", r"$H = g(X \star W + b)$",
               r"$16\ \mathrm{units}\ (4 \times 4),\ \mathrm{still}\ 9\ \mathrm{weights}$")
c.save("s4-conv-units", OUT)
