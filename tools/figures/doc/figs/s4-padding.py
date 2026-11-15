"""s4-padding: a 5x5 image X padded with one ring of zeros (p = 1) so that a 2x2 kernel
W = [[0, 1/2], [1/2, 0]] can reach the border pixels; the output is 6x6.
Highlighted: a window that is half padding, reaching the top border pixel of X, and its output."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, grey_cells, rect, tint, OCHRE, TERRA, MUTED, TEXT, OUT

X = np.array([[0, 0, 255, 0, 0], [0, 0, 255, 0, 0], [0, 0, 255, 0, 0], [0, 255, 0, 0, 0], [255, 0, 0, 0, 0]])
P = np.pad(X, 1)
W = np.array([[0, 0.5], [0.5, 0]])
Y = np.array([[(P[i:i + 2, j:j + 2] * W).sum() for j in range(6)] for i in range(6)])

CELL = 96
c = Canvas(1880, 860)
fcs, tcs = grey_cells(P, 0, 255)
for i in range(7):
    for j in range(7):
        if i in (0, 6) or j in (0, 6):          # the padding ring
            fcs[i][j] = tint(OCHRE, 0.45)
            tcs[i][j] = TEXT
fmt = lambda v: "{:g}".format(v)
PX, PY = 50, 80
grid(c, PX, PY, P, CELL, fcs=fcs, tc=tcs, fmt=fmt, fs=24)
rect(c, PX + CELL, PY + CELL, 5 * CELL, 5 * CELL, fc="none", ec="#111111", lw=3.0, z=6)
KX, KY = 860, 80 + 2.5 * CELL
grid(c, KX, KY, W, CELL, fmt=lambda v: r"\frac{1}{2}" if v else "0", fs=28)
fy, ty = grey_cells(Y, 0, 255)
OX, OY = 1250, 80 + 0.5 * CELL
grid(c, OX, OY, Y, CELL, fcs=fy, tc=ty, fmt=fmt, fs=17)
# the window at position (0, 3) -> output (0, 3): reaches the pixel in row 0 of X
i, j = 0, 3
rect(c, PX + j * CELL, PY + i * CELL, 2 * CELL, 2 * CELL, fc="none", ec=TERRA, lw=7, z=8)
rect(c, OX + j * CELL, OY + i * CELL, CELL, CELL, fc="none", ec=TERRA, lw=7, z=8)
c.text(PX + 3.5 * CELL, PY + 7 * CELL + 55, r"$X\ \mathrm{padded}\ (p = 1)$", fs=34)
c.text(KX + CELL, KY + 2 * CELL + 55, r"$W$", fs=34)
c.text(OX + 3 * CELL, OY + 6 * CELL + 55, r"$X \star W$", fs=34)
c.text((PX + 7 * CELL + KX) / 2, KY + CELL, r"$\star$", fs=52)
c.text((KX + 2 * CELL + OX) / 2, KY + CELL, r"$=$", fs=52)
c.save("s4-padding", OUT)
print(Y)
