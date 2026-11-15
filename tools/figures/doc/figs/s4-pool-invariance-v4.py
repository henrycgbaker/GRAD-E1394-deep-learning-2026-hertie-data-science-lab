"""s4-pool-invariance-v4: as v3 with the shift made obvious: the old position is a strong blue ghost in H-prime, and
short arrows run from the ghost to the new position at the three ends of the shape.
v3 note: local invariance of max pooling on a bigger grid, so the two maps read as the SAME shape,
shifted. A 16 x 16 map H with a one-pixel-thick shape (a vertical stroke meeting a horizontal one); H' is H moved one
pixel right and one pixel down (the old position is left as a faint ghost in H'). 2 x 2 max pooling, stride 2 (window
boundaries drawn as thin lines) gives the SAME 8 x 8 pooled map for both, because every active cell stays inside its
pooling window. One window is followed in gold in both maps, with its cell in the pooled map. No numbers: white = 1."""
from s4_web_common import *

N = 16
A = np.zeros((N, N), int)
A[2:13, 6] = 1
A[8, 6:13] = 1
B = np.roll(np.roll(A, 1, axis=0), 1, axis=1)
pool = lambda X: X.reshape(N // 2, 2, N // 2, 2).max(axis=(1, 3))   # noqa: E731
assert (pool(A) == pool(B)).all() and (A != B).any()
M = pool(A)
CELL, MC = 36, 54
Y0 = 130
c = Canvas(2220, 900)
DARK = "#1e1e1e"


def draw(X, x0, title, sym, ghost=None):
    fcs = [["white" if X[i, j] else (tint(BLUE, 0.85) if ghost is not None and ghost[i, j] else DARK) for j in range(N)]
           for i in range(N)]
    grid(c, x0, Y0, X, CELL, fcs=fcs, show=False, ec="#4a4a4a", lw=0.8)
    for k in range(2, N, 2):
        c.ax.plot([x0 + k * CELL] * 2, [Y0, Y0 + N * CELL], color=TERRA, lw=1.6, zorder=7, alpha=0.9)
        c.ax.plot([x0, x0 + N * CELL], [Y0 + k * CELL] * 2, color=TERRA, lw=1.6, zorder=7, alpha=0.9)
    rect(c, x0 + 6 * CELL, Y0 + 2 * CELL, 2 * CELL, 2 * CELL, fc="none", ec=OCHRE, lw=6, z=9)
    labels(c, x0 + N * CELL / 2, Y0, Y0 + N * CELL, title, sym, rf"${N} \times {N}$", fs=30)


AX, BX = 70, 2220 - 70 - N * CELL
draw(A, AX, "map", r"$H$")
draw(B, BX, "same map, shifted", r"$H'$", ghost=A)
for (i, j) in [(2, 6), (12, 6), (8, 12), (8, 9)]:      # ghost cell -> its new cell, one pixel right and down
    p0 = (BX + (j + .5) * CELL, Y0 + (i + .5) * CELL)
    p1 = (BX + (j + 1.5) * CELL, Y0 + (i + 1.5) * CELL)
    harrow(c, p0, p1, color=TERRA, lw=4.5, head=22, z=12)
MX = (AX + N * CELL + BX) / 2 - 4 * MC
MY = Y0 + N * CELL / 2 - 4 * MC
fm = [["white" if v else DARK for v in row] for row in M]
grid(c, MX, MY, M, MC, fcs=fm, show=False, ec="#4a4a4a", lw=0.8, outline=TERRA, outline_lw=4)
rect(c, MX + 3 * MC, MY + MC, MC, MC, fc="none", ec=OCHRE, lw=6, z=9)
c.text(MX + 4 * MC, MY - 48, r"$\mathrm{max}$-$\mathrm{pooled}$", fs=30)
c.text(MX + 4 * MC, MY + 8 * MC + 58, r"$\mathrm{pool}(H) = \mathrm{pool}(H')$", fs=30)
c.text(MX + 4 * MC, MY + 8 * MC + 118, r"$8 \times 8$", fs=23, color=MUTED)
ym = Y0 + N * CELL / 2
harrow(c, (AX + N * CELL + 30, ym), (MX - 30, ym), lw=3.4)
harrow(c, (BX - 30, ym), (MX + 8 * MC + 30, ym), lw=3.4)
c.save("s4-pool-invariance-v4", OUT)
