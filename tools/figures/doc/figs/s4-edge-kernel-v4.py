"""s4-edge-kernel-v4: the edge-kernel figure with every cell numbered. A 10x10 image holding a bright 4x6 square,
the horizontal-edge kernel W, and the 8x8 feature map X * W. Read the numbers: +3 along the top edge (dark above,
bright below), -3 along the bottom edge, 0 inside the square and in the background, smaller values at the corners
where the window only half-covers the edge. Map colour (v3): diverging red (+) / white (0) / blue (-), shared by the kernel and the map, with a small key below."""
from s4_web_common import *

X = np.zeros((10, 10), int)
X[3:7, 2:8] = 1
W = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
M = corr(X, W)
c = Canvas(2400, 1000)
CELL = 62
X0, Y0 = 70, 170
fx, tx = grey_cells(X, 0, 1)
grid(c, X0, Y0, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=22)
labels(c, X0 + 5 * CELL, Y0, Y0 + 10 * CELL, "image", r"$X$", r"$10 \times 10$")
c.text(X0 + 10 * CELL + 90, Y0 + 5 * CELL, r"$\star$", fs=52)
KC = 90
KX, KY = X0 + 10 * CELL + 190, Y0 + 5 * CELL - 1.5 * KC
grid(c, KX, KY, W, KC, fcs=dcol(W),
     fmt=lambda v: f"${v:+d}$" if v else "$0$", fs=26)
labels(c, KX + 1.5 * KC, KY, KY + 3 * KC, "kernel", r"$W$", r"$3 \times 3$")
c.text(KX + 3 * KC + 100, Y0 + 5 * CELL, r"$=$", fs=52)
MX, MY = KX + 3 * KC + 200, Y0 + CELL
MC = 72
MY = Y0 + 5 * CELL - 4 * MC
grid(c, MX, MY, M, MC, fcs=dcol(M, 3), fmt=lambda v: f"${int(v):+d}$" if v else "$0$", fs=20)
labels(c, MX + 4 * MC, MY, MY + 8 * MC, r"$\mathrm{pre}$-$\mathrm{activation\ map}$", r"$Z$", r"$8 \times 8$")
pass  # dkey(c, MX + 4 * MC, MY + 8 * MC + 150)
c.save("s4-edge-kernel-v4", OUT)
print(M)
