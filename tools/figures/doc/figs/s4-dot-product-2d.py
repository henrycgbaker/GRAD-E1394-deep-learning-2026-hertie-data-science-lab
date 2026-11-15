"""s4-dot-product-2d: the local dot product kept in 2-D. Patch of X and template W side by side, joined by a dot:
their dot product is the sum over all p, q of X_pq W_pq, read cell against matching cell (gold pairs), = 6.
No flattening: the grid stays a grid. (s4-dot-product is the flattened version, now a Go deeper.)"""
from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
P = np.array([[0, 1, 0]] * 3)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
c = Canvas(2300, 1000)
CELL, Y0 = 130, 200
x0 = 160
fx, tx = grey_cells(P, 0, 1)
grid(c, x0, Y0, P, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=34)
labels(c, x0 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "window of X", r"$X_{pq}$", None)
c.text(x0 + 3 * CELL + 110, Y0 + 1.5 * CELL, r"$\cdot$", fs=90)
x1 = x0 + 3 * CELL + 220
grid(c, x1, Y0, W, CELL, fcs=kcol(W), fmt=SG, fs=32)
labels(c, x1 + 1.5 * CELL, Y0, Y0 + 3 * CELL, "template", r"$W_{pq}$", None)
# one matching pair outlined: cell (p, q) of the patch meets cell (p, q) of the template
for xx in (x0, x1):
    rect(c, xx + CELL, Y0 + CELL, CELL, CELL, fc="none", ec=OCHRE, lw=7, z=9)
c.text(x1 + 3 * CELL + 110, Y0 + 1.5 * CELL, r"$=$", fs=60)
sx = x1 + 3 * CELL + 290
rect(c, sx - 80, Y0 + 1.5 * CELL - 80, 160, 160, fc=pcol([[6]], 6)[0][0], ec=OCHRE, lw=6, z=3)
c.text(sx, Y0 + 1.5 * CELL, r"$6$", fs=52, z=6)
labels(c, sx, Y0 + 1.5 * CELL - 80, Y0 + 1.5 * CELL + 80, "score", None, None)
c.text(1150, Y0 + 3 * CELL + 230, r"$\sum_{p,q}\; X_{pq}\,W_{pq} \;=\; 6$", fs=38)
c.save("s4-dot-product-2d", OUT)
