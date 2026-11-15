"""s4-pool-invariance-v2: the house-style replacement for the borrowed 'small shifts' pooling figure, with numbers that
can be checked. Two 6 x 6 maps (0/1) whose stroke sits one pixel apart, X and X'; 2 x 2 max pooling, stride 2, gives
the SAME 3 x 3 pooled map for both. Pooling windows are marked by thin lines; one window is followed in gold in both
inputs (the 1 sits in a different cell of it) and so is its cell in the pooled map."""
from s4_web_common import *

A = np.zeros((6, 6), int)
B = np.zeros((6, 6), int)
for (i, j) in [(0, 2), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)]:
    A[i, j] = 1
for (i, j) in [(0, 3), (1, 3), (2, 3), (3, 0), (4, 1), (5, 1)]:
    B[i, j] = 1
pool = lambda X: X.reshape(3, 2, 3, 2).max(axis=(1, 3))   # noqa: E731
assert (pool(A) == pool(B)).all() and (A != B).any()
M = pool(A)
CELL, MC = 84, 100
Y0 = 130
c = Canvas(2060, 860)


def draw(X, x0, title, sym):
    fcs, tcs = grey_cells(X, 0, 1)
    grid(c, x0, Y0, X, CELL, fcs=fcs, tc=tcs, fmt="{:d}", fs=26)
    for k in (2, 4):
        c.ax.plot([x0 + k * CELL] * 2, [Y0, Y0 + 6 * CELL], color=TERRA, lw=3.5, zorder=7)
        c.ax.plot([x0, x0 + 6 * CELL], [Y0 + k * CELL] * 2, color=TERRA, lw=3.5, zorder=7)
    rect(c, x0, Y0 + 2 * CELL, 2 * CELL, 2 * CELL, fc="none", ec=OCHRE, lw=7, z=9)
    labels(c, x0 + 3 * CELL, Y0, Y0 + 6 * CELL, title, sym, r"$6 \times 6$", fs=30)


AX, BX = 70, 2060 - 70 - 6 * CELL
draw(A, AX, "map", r"$H$")
draw(B, BX, "map, shifted", r"$H'$")
MX = (AX + 6 * CELL + BX) / 2 - 1.5 * MC
MY = Y0 + 3 * CELL - 1.5 * MC
fm, tm = grey_cells(M, 0, 1)
grid(c, MX, MY, M, MC, fcs=fm, tc=tm, fmt="{:d}", fs=28, outline=TERRA, outline_lw=4)
rect(c, MX, MY + MC, MC, MC, fc="none", ec=OCHRE, lw=7, z=9)
c.text(MX + 1.5 * MC, MY - 48, r"$\mathrm{max}$-$\mathrm{pooled}$", fs=30)
c.text(MX + 1.5 * MC, MY + 3 * MC + 58, r"$\mathrm{pool}(H) = \mathrm{pool}(H')$", fs=30)
c.text(MX + 1.5 * MC, MY + 3 * MC + 118, r"$3 \times 3$", fs=23, color=MUTED)
ym = Y0 + 3 * CELL
harrow(c, (AX + 6 * CELL + 35, ym), (MX - 35, ym), lw=3.4)
harrow(c, (BX - 35, ym), (MX + 3 * MC + 35, ym), lw=3.4)
c.save("s4-pool-invariance-v2", OUT)
