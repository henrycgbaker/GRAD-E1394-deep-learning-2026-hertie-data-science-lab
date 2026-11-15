"""s4-edge-kernel: a horizontal-edge kernel W on a bright square. The feature map X * W is
+3 along the top edge (dark above, bright below), -3 along the bottom edge, 0 elsewhere."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from s34_common import (Canvas, grid, rect, tint, BLUE, TERRA, TEXT, MUTED, OUT)

N = 24
X = np.zeros((N, N))
X[7:17, 6:18] = 1
W = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
M = np.array([[(X[i:i + 3, j:j + 3] * W).sum() for j in range(N - 2)] for i in range(N - 2)])
from s34_common import PLUM
cmap = LinearSegmentedColormap.from_list("plum", ["white", PLUM])

c = Canvas(1900, 860)
S = 560                       # image side on the canvas
X0, Y0 = 50, 110
c.ax.imshow(X, cmap="gray", vmin=0, vmax=1, extent=(X0, X0 + S, Y0 + S, Y0), zorder=2,
            interpolation="nearest")
rect(c, X0, Y0, S, S, fc="none", lw=2.5, z=3)
CELL = 100
KX, KY = 760, Y0 + S / 2 - 1.5 * CELL
from s34_common import grey_cells, OCHRE
fcs = [[tint(BLUE, 0.12 + 0.36 * (v + 1)) for v in row] for row in W]
grid(c, KX, KY, W, CELL, fcs=fcs, fmt=lambda v: f"{v:+d}" if v else "0", fs=27)
M0 = 1250
c.ax.imshow(M, cmap=cmap, vmin=-3, vmax=3, extent=(M0, M0 + S, Y0 + S, Y0), zorder=2,
            interpolation="nearest")
rect(c, M0, Y0, S, S, fc="none", lw=2.5, z=3)
for x_, yt, yb, t_, sy, dm in ((X0 + S / 2, Y0, Y0 + S, "image", r"$X$", r"$24 \times 24$"), (KX + 1.5 * CELL, KY, KY + 3 * CELL, "kernel", r"$W$", r"$3 \times 3$"), (M0 + S / 2, Y0, Y0 + S, r"feature\ map", r"$X \star W$", r"$22 \times 22$")):
    c.text(x_, yt - 45, r"$\mathrm{" + t_ + "}$", fs=32)
    c.text(x_, yb + 55, sy, fs=40)
    c.text(x_, yb + 112, dm, fs=25, color=MUTED)
c.text((X0 + S + KX) / 2, Y0 + S / 2, r"$\star$", fs=56)
c.text((KX + 3 * CELL + M0) / 2, Y0 + S / 2, r"$=$", fs=56)
# values on the two edges
c.text(M0 + 58, Y0 + S * 7 / 24, r"$+3$", fs=30, color=TEXT)
c.text(M0 + 58, Y0 + S * 16 / 24, r"$-3$", fs=30, color=TEXT)
c.save("s4-edge-kernel", OUT)
