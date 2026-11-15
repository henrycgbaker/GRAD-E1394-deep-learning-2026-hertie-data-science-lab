"""s4-pool-invariance: two 6x6 inputs whose stroke sits one pixel apart give the same
3x3 max-pooled map (2x2 windows, stride 2): small shifts inside a window are forgotten."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, grey_cells, rect, harrow, tint, TERRA, ARROW_DARK, OUT

A = np.zeros((6, 6), int)
B = np.zeros((6, 6), int)
for (i, j) in [(0, 2), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)]:
    A[i, j] = 1
for (i, j) in [(0, 3), (1, 3), (2, 3), (3, 0), (4, 1), (5, 1)]:
    B[i, j] = 1
pool = lambda X: X.reshape(3, 2, 3, 2).max(axis=(1, 3))
assert (pool(A) == pool(B)).all() and (A != B).any()
M = pool(A)

CELL = 80
c = Canvas(1700, 660)


def draw(X, x0, other):
    fcs, tcs = grey_cells(X, 0, 1)
    grid(c, x0, 60, X, CELL, fcs=fcs, tc=tcs, show=False)
    for k in (2, 4):                               # pooling-window boundaries
        c.ax.plot([x0 + k * CELL] * 2, [60, 60 + 6 * CELL], color=TERRA, lw=3, zorder=7)
        c.ax.plot([x0, x0 + 6 * CELL], [60 + k * CELL] * 2, color=TERRA, lw=3, zorder=7)


draw(A, 50, B)
draw(B, 1170, A)
fm, _ = grey_cells(M, 0, 1)
MX = 850 - 1.5 * CELL * 1.25
grid(c, MX, 60 + 1.5 * CELL - 0.25 * CELL, M, CELL * 1.25, fcs=fm, show=False, outline=TERRA, outline_lw=4)
harrow(c, (50 + 6 * CELL + 25, 300), (MX - 25, 300), color=ARROW_DARK, lw=4, head=30)
harrow(c, (1170 - 25, 300), (MX + 3 * CELL * 1.25 + 25, 300), color=ARROW_DARK, lw=4, head=30)
c.text(50 + 3 * CELL, 60 + 6 * CELL + 55, r"$X$", fs=36)
c.text(1170 + 3 * CELL, 60 + 6 * CELL + 55, r"$X'$", fs=36)
c.save("s4-pool-invariance", OUT)
