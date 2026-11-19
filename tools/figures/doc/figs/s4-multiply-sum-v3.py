"""s4-multiply-sum-v3: v2 with the "2. sum" label written as the maths symbol (2. Σ).
s4-multiply-sum-v2: as s4-multiply-sum, but kernel, products and score on the blue-white-red heatmap scale
(same as the other kernel/feature-map figures); "template" -> "kernel"."""

from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
P = X[0:3, 0:3]
Pr = P * W
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
NUM = lambda v: f"${int(v)}$"                       # noqa: E731

# ---- figure 1: multiply element-wise, then sum ------------------------------------------------
c = Canvas(2500, 760)
CELL, Y0 = 100, 200
x0 = 90
fx, tx = grey_cells(P, 0, 1)
grid(c, x0, Y0, P, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=30)
labels(c, x0 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "window of X", None, None)
c.text(x0 + 3 * CELL + 95, Y0 + 1.5 * CELL, r"$\odot$", fs=52)
x1 = x0 + 3 * CELL + 190
grid(c, x1, Y0, W, CELL, fcs=dcol(W), fmt=SG, fs=28)
labels(c, x1 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "kernel", r"$W$", None)
c.text(x1 + 3 * CELL + 95, Y0 + 1.5 * CELL, r"$=$", fs=52)
x2 = x1 + 3 * CELL + 190
grid(c, x2, Y0, Pr, CELL, fcs=dcol(Pr, lim=2), fmt=SG, fs=28)
labels(c, x2 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "products", None, None)
c.text(x2 + 1.5 * CELL, Y0 + 3 * CELL + 50, T("1. multiply cell by cell"), fs=24, color=MUTED)
harrow(c, (x2 + 3 * CELL + 40, Y0 + 1.5 * CELL), (x2 + 3 * CELL + 220, Y0 + 1.5 * CELL), lw=3.4)
c.text(x2 + 3 * CELL + 130, Y0 + 1.5 * CELL - 40, r"$\mathrm{2.}\ \Sigma$", fs=26, color=MUTED)
sx = x2 + 3 * CELL + 340
rect(c, sx - 70, Y0 + 1.5 * CELL - 70, 140, 140, fc=dcol([[6]], 6)[0][0], ec=OCHRE, lw=6, z=3)
c.text(sx, Y0 + 1.5 * CELL, r"$6$", fs=46, z=6)
labels(c, sx, Y0 + 1.5 * CELL - 70, Y0 + 1.5 * CELL + 70, "one score", None, None)
c.text(1250, Y0 + 3 * CELL + 170, r"$0+2+0\;+\;0+2+0\;+\;0+2+0 \;=\; 6$", fs=30, color=MUTED)
c.save("s4-multiply-sum-v3", OUT)
