"""s4-web-volume (after the CS231n convolution demo): one kernel spans every input channel. Each channel's 3x3
window (gold) is multiplied by its own slice of the kernel (blue); the three sums are added into ONE number of
ONE feature map (plum). Numbers written in so the arithmetic can be checked."""
from s4_web_common import *

rng = np.random.default_rng(7)
X = rng.integers(0, 3, (3, 5, 5))
W = rng.integers(-1, 2, (3, 3, 3))
Y = sum(corr(X[ch], W[ch]) for ch in range(3))
pi, pj = 1, 1
parts = [int((X[ch, pi:pi + 3, pj:pj + 3] * W[ch]).sum()) for ch in range(3)]

c = Canvas(2700, 1640)
CELL, X0, Y0, ROW = 70, 150, 150, 440
KX = X0 + 5 * CELL + 240
names = ["red", "green", "blue"]
for ch in range(3):
    y = Y0 + ch * ROW
    fx, tx = grey_cells(X[ch], 0, 2)
    grid(c, X0, y, X[ch], CELL, fcs=fx, tc=tx, fmt="{:d}", fs=24)
    rect(c, X0 + pj * CELL, y + pi * CELL, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=6, z=9)
    c.text(X0 - 80, y + 2.5 * CELL, T(names[ch]), fs=26, color=MUTED)
    c.text(X0 + 5 * CELL + 120, y + 2.5 * CELL, r"$\star$", fs=44)
    ky = y + CELL
    grid(c, KX, ky, W[ch], CELL, fcs=kcol(W[ch], -1, 1), fmt=lambda v: f"${int(v):+d}$" if v else "$0$", fs=22)
    c.text(KX + 3 * CELL + 120, ky + 1.5 * CELL, r"$=$", fs=40)
    c.text(KX + 3 * CELL + 240, ky + 1.5 * CELL, rf"${parts[ch]}$", fs=32)
    c.ax.add_patch(Circle((KX + 3 * CELL + 240, ky + 1.5 * CELL), 56, fc=tint(OCHRE, 0.2), ec=OCHRE, lw=3,
                          zorder=1))
# sum node
SX = KX + 3 * CELL + 520
SY = Y0 + ROW + 2.5 * CELL
c.ax.add_patch(Circle((SX, SY), 52, fc="white", ec=EDGE, lw=4, zorder=5))
c.text(SX, SY, r"$+$", fs=48, z=8)
for ch in range(3):
    ky = Y0 + ch * ROW + CELL + 1.5 * CELL
    c.ax.plot([KX + 3 * CELL + 296, SX - 52], [ky, SY], color=OCHRE, lw=2.6, zorder=2)
# output map
OX, OY = SX + 260, SY - 1.5 * CELL
grid(c, OX, OY, Y, CELL, fcs=pcol(np.maximum(Y, 0), max(Y.max(), 1)), fmt="{:d}", fs=24)
rect(c, OX + pj * CELL, OY + pi * CELL, CELL, CELL, fc="none", ec=OCHRE, lw=6, z=9)
harrow(c, (SX + 55, SY), (OX + pj * CELL - 8, OY + (pi + .5) * CELL), color=OCHRE, lw=3)
labels(c, X0 + 2.5 * CELL, Y0, Y0 + 2 * ROW + 5 * CELL, "input", r"$X$", r"$3 \times 5 \times 5$")
labels(c, KX + 1.5 * CELL, Y0 + CELL, Y0 + 2 * ROW + 4 * CELL, "one kernel", r"$W$", r"$3 \times 3 \times 3$")
labels(c, OX + 1.5 * CELL, OY, OY + 3 * CELL, "one feature map", r"$X \star W$", r"$3 \times 3$")
c.save("s4-web-volume", OUT)
print(Y, parts, Y[pi, pj])
