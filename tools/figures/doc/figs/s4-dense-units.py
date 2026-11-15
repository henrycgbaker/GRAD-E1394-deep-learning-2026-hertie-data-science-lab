"""s4-dense-units: the dense half of s4-dense-vs-local, built up in three panels.
  1  one dense unit: every pixel of a 6 x 6 patch wired in, each with its own weight (as before)
  2  a second unit: another 36 weights of its own
  3  a layer of d units: 36 x d weights, h = xW
Each unit's weights drawn in its own hue, shades varying = different weight values.
s4-conv-units draws the convolution half as its own figure."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.patches import Circle
from s34_common import Canvas, grid, grey_cells, rect, tint, BLUE, TERRA, SAGE, TEAL, OCHRE, MUTED, TEXT, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0
P = G[18:24, 20:26]
fx, _ = grey_cells(P, 0, 1)
n, CELL = 6, 56
HUES = ["#555555", TERRA, SAGE, TEAL, OCHRE]


def pix(c, x0, y0):
    grid(c, x0, y0, P, CELL, fcs=fx, show=False)
    return [(x0 + (j + .5) * CELL, y0 + (i + .5) * CELL) for i in range(n) for j in range(n)]


def unit(c, x, y, col, r=36):
    c.ax.add_patch(Circle((x, y), r, fc="white", ec=col, lw=4.5, zorder=8))


def wire(c, centres, ux, uy, col, seed, lw=1.5):
    t = np.random.default_rng(seed).uniform(0.25, 0.95, len(centres))
    for (px, py), tt in zip(centres, t):
        c.ax.plot([px, ux], [py, uy], color=tint(col, tt), lw=lw, zorder=1)


def labels(c, x, ytop, ybot, title, sym, dims):
    c.text(x, ytop - 60, T(title), fs=30)
    c.text(x, ybot + 60, sym, fs=34)
    c.text(x, ybot + 120, dims, fs=23, color=MUTED)


c = Canvas(3300, 760)
Y0 = 170
PW = 1100
for k in range(3):
    x0 = 70 + k * PW
    cs = pix(c, x0, Y0)
    ux = x0 + 6 * CELL + 520
    mid = Y0 + 3 * CELL
    if k == 0:
        wire(c, cs, ux, mid, HUES[0], 3)
        unit(c, ux, mid, TEXT)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "one unit", r"$h_1$", T("36 weights"))
    elif k == 1:
        ys = [mid - 90, mid + 90]
        for j, uy in enumerate(ys):
            wire(c, cs, ux, uy, HUES[j], 3 + j)
            unit(c, ux, uy, TEXT)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "a second unit", r"$h_1,\ h_2$", T("36 + 36 weights"))
    else:
        ys = np.linspace(Y0 + 10, Y0 + 6 * CELL - 10, 5)
        for j, uy in enumerate(ys):
            if j == 3:
                c.text(ux, uy - 4, r"$\vdots$", fs=34)
                continue
            jj = j if j < 3 else 4
            wire(c, cs, ux, uy, HUES[jj], 3 + jj, lw=1.1)
            unit(c, ux, uy, TEXT, r=26)
        labels(c, (x0 + ux) / 2, Y0, Y0 + 6 * CELL, "a layer of d units", r"$h = g(xW + b)$",
               r"$x:\ 1 \times 36 \quad W:\ 36 \times d$")
c.save("s4-dense-units", OUT)
