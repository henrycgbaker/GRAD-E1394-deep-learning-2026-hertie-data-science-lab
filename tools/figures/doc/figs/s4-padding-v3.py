"""s4-padding-v2: padding that really keeps the size. A 5 x 5 image X (0/1, a stroke) padded with one ring of zeros
(p = 1) is 7 x 7; a 3 x 3 kernel (the vertical-line detector) then gives a 5 x 5 map: the same size as X unpadded.
The followed window is the far top-left one (gold): mostly padding, centred on X's corner pixel; its map cell is gold.
Dims under every grid. Padding ring light grey, X outlined inside it; image grey, kernel and map on the diverging scale."""
from s4_web_common import *

X = np.array([[0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
P = np.pad(X, 1)
W = np.array([[-1, 2, -1]] * 3)
Y = corr(P, W)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
RING = "#e6e6e6"
CELL = 90
c = Canvas(1900, 960)
PX, PY = 80, 130
fcs, tcs = grey_cells(P, 0, 1)
for i in range(7):
    for j in range(7):
        if i in (0, 6) or j in (0, 6):
            fcs[i][j], tcs[i][j] = RING, MUTED
grid(c, PX, PY, P, CELL, fcs=fcs, tc=tcs, fmt="{:d}", fs=26)
rect(c, PX + CELL, PY + CELL, 5 * CELL, 5 * CELL, fc="none", ec=EDGE, lw=3.0, z=6)
rect(c, PX, PY, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, PX + 3.5 * CELL, PY, PY + 7 * CELL, "image, padded", r"$X\ \mathrm{padded},\ p = 1$",
       r"$7 \times 7 \quad (X:\ 5 \times 5)$", fs=30)
MID = PY + 3.5 * CELL
xs = PX + 7 * CELL + 100
c.text(xs, MID, r"$\star$", fs=54)
KX = xs + 100
grid(c, KX, MID - 1.5 * CELL, W, CELL, fcs=dcol(W, 3), fmt=SG, fs=26)
labels(c, KX + 1.5 * CELL, MID - 1.5 * CELL, MID + 1.5 * CELL, "kernel", r"$W$", r"$3 \times 3$", fs=30)
xe = KX + 3 * CELL + 100
c.text(xe, MID, r"$=$", fs=54)
OX = xe + 100
OY = MID - 2.5 * CELL
grid(c, OX, OY, Y, CELL, fcs=dcol(Y), fmt=SG, fs=26)
rect(c, OX, OY, CELL, CELL, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, OX + 2.5 * CELL, OY, OY + 5 * CELL, r"$\mathrm{pre}$-$\mathrm{activation\ map}$", r"$Z$", r"$5 \times 5$", fs=30)
pass  # dkey(c, OX + 2.5 * CELL, OY + 5 * CELL + 190)
c.save("s4-padding-v3", OUT)
print(Y)
