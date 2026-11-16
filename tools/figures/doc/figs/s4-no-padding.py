"""s4-no-padding: the problem padding solves. The same 5 x 5 image X and vertical-line kernel as s4-padding-v2, but
without padding: the 3 x 3 kernel only fits in 3 x 3 positions, so the map shrinks to 3 x 3 (k - 1 = 2 smaller).
The followed window is the top-left one that fits (gold) and its map cell. Same layout and scale as s4-padding-v2."""
from s4_web_common import *

X = np.array([[0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
W = np.array([[-1, 2, -1]] * 3)
Y = corr(X, W)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
CELL = 90
c = Canvas(1900, 960)
PX, PY = 80 + CELL, 130 + CELL
fcs, tcs = grey_cells(X, 0, 1)
grid(c, PX, PY, X, CELL, fcs=fcs, tc=tcs, fmt="{:d}", fs=26)
rect(c, PX, PY, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, PX + 2.5 * CELL, PY, PY + 5 * CELL, "image", r"$X$", r"$5 \times 5$", fs=30)
MID = 130 + 3.5 * CELL
xs = 80 + 7 * CELL + 100
c.text(xs, MID, r"$\star$", fs=54)
KX = xs + 100
grid(c, KX, MID - 1.5 * CELL, W, CELL, fcs=dcol(W, 3), fmt=SG, fs=26)
labels(c, KX + 1.5 * CELL, MID - 1.5 * CELL, MID + 1.5 * CELL, "kernel", r"$W$", r"$3 \times 3$", fs=30)
xe = KX + 3 * CELL + 100
c.text(xe, MID, r"$=$", fs=54)
OX = xe + 100 + CELL
OY = MID - 1.5 * CELL
grid(c, OX, OY, Y, CELL, fcs=dcol(Y), fmt=SG, fs=26)
rect(c, OX, OY, CELL, CELL, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, OX + 1.5 * CELL, OY, OY + 3 * CELL, r"$\mathrm{pre}$-$\mathrm{activation\ map}$", r"$Z$", r"$3 \times 3$", fs=30)
pass  # dkey(c, OX + 1.5 * CELL, OY + 3 * CELL + 190)
c.save("s4-no-padding", OUT)
print(Y)
