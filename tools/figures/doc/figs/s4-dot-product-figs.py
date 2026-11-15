"""Two figures for the 'convolution operation: a local dot product' slide, both using the vertical-line template W
(-1 +2 -1 per row) and the first window of the 7x7 image from s4-kernel-slide-v7, so all the template figures match.
  s4-multiply-sum : 1. multiply element-wise (patch of X times W, cell by cell)  2. sum  -> one score (6)
  s4-dot-product  : the same numbers as two rows of 9 (patch flattened, template flattened): x . w = 6,
                    i.e. exactly what one dense unit does, but on 9 neighbouring pixels."""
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
grid(c, x1, Y0, W, CELL, fcs=kcol(W), fmt=SG, fs=28)
labels(c, x1 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "template", r"$W$", None)
c.text(x1 + 3 * CELL + 95, Y0 + 1.5 * CELL, r"$=$", fs=52)
x2 = x1 + 3 * CELL + 190
grid(c, x2, Y0, Pr, CELL, fcs=[["white"] * 3] * 3, fmt=SG, fs=28)
labels(c, x2 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "products", None, None)
c.text(x2 + 1.5 * CELL, Y0 + 3 * CELL + 50, T("1. multiply cell by cell"), fs=24, color=MUTED)
harrow(c, (x2 + 3 * CELL + 40, Y0 + 1.5 * CELL), (x2 + 3 * CELL + 220, Y0 + 1.5 * CELL), lw=3.4)
c.text(x2 + 3 * CELL + 130, Y0 + 1.5 * CELL - 45, T("2. sum"), fs=30)
sx = x2 + 3 * CELL + 340
rect(c, sx - 70, Y0 + 1.5 * CELL - 70, 140, 140, fc=pcol([[6]], 6)[0][0], ec=OCHRE, lw=6, z=3)
c.text(sx, Y0 + 1.5 * CELL, r"$6$", fs=46, z=6)
labels(c, sx, Y0 + 1.5 * CELL - 70, Y0 + 1.5 * CELL + 70, "one score", None, None)
c.text(1250, Y0 + 3 * CELL + 170, r"$0+2+0\;+\;0+2+0\;+\;0+2+0 \;=\; 6$", fs=30, color=MUTED)
c.save("s4-multiply-sum", OUT)

# ---- figure 2: the same as a dot product of two rows ------------------------------------------
c = Canvas(2700, 960)
CELL, X0 = 120, 650
xr, wr, pr = P.reshape(1, -1), W.reshape(1, -1), Pr.reshape(1, -1)
fx, tx = grey_cells(xr, 0, 1)
grid(c, X0, 150, xr, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=30)
grid(c, X0, 330, wr, CELL, fcs=kcol(wr), fmt=SG, fs=28)
grid(c, X0, 560, pr, CELL, fcs=[["white"] * 9], fmt=SG, fs=28)
for k in range(9):
    xc = X0 + (k + .5) * CELL
    c.ax.plot([xc, xc], [450 + 8, 560 - 8], color=MUTED, lw=1.6, zorder=1, ls=(0, (4, 4)))
c.text(X0 - 40, 150 + CELL / 2, r"$\mathbf{x}\ \ (\mathrm{window,\ flattened})$", fs=27, ha="right")
c.text(X0 - 40, 330 + CELL / 2, r"$\mathbf{w}\ \ (\mathrm{template,\ flattened})$", fs=27, ha="right", color=BLUE)
c.text(X0 - 40, 560 + CELL / 2, T("multiply"), fs=27, ha="right", color=MUTED)
c.text(X0 + 9 * CELL + 60, 560 + CELL / 2, r"$\to$", fs=44)
c.text(X0 + 9 * CELL + 170, 560 + CELL / 2, T("sum"), fs=27, color=MUTED)
sx = X0 + 9 * CELL + 340
rect(c, sx - 70, 560 + CELL / 2 - 70, 140, 140, fc=pcol([[6]], 6)[0][0], ec=OCHRE, lw=6, z=3)
c.text(sx, 560 + CELL / 2, r"$6$", fs=46, z=6)
c.text(X0 + 4.5 * CELL, 840, r"$\mathbf{x} \cdot \mathbf{w} \;=\; \sum_{k=1}^{9} x_k\, w_k \;=\; 6$", fs=34)
c.save("s4-dot-product", OUT)
