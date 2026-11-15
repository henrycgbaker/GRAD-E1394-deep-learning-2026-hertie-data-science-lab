"""s4-web-blur-average (after 3Blue1Brown, 'But what is a convolution?'): a kernel is a recipe for a weighted average
of a neighbourhood. Left: a 1-D row of pixel values, a 3-wide kernel of 1/3s at one position, and the averaged row
(each output = mean of the three values above it). Right: the same idea in 2-D, a 5x5 average on the tile.
Input and output grey (they are both images here), kernel blue, the followed window gold."""
from s4_web_common import *

x = np.array([1, 2, 1, 2, 1, 8, 9, 8, 9, 8])
k = np.array([1, 1, 1]) / 3
y = np.array([x[i:i + 3].mean() for i in range(len(x) - 2)])

c = Canvas(2900, 760)
CELL, X0, Y0 = 110, 70, 170
fx, tx = grey_cells(x[None, :], 0, 10)
grid(c, X0, Y0, x[None, :], CELL, fcs=fx, tc=tx, fmt="{:d}", fs=30)
c.text(X0 + 5 * CELL, Y0 - 50, T("pixel values"), fs=28)
pos = 4
KY = Y0 + CELL + 110
grid(c, X0 + pos * CELL, KY, k[None, :], CELL, fcs=[[tint(BLUE, 0.45)] * 3], fmt=lambda v: r"$\frac{1}{3}$", fs=30)
rect(c, X0 + pos * CELL, Y0, 3 * CELL, CELL, fc="none", ec=OCHRE, lw=6, z=9)
c.text(X0 + pos * CELL + 3 * CELL + 120, KY + CELL / 2, T("kernel W"), fs=26, color=MUTED)
OY = KY + CELL + 120
fy, ty = grey_cells(y[None, :], 0, 10)
grid(c, X0 + CELL, OY, y[None, :], CELL, fcs=fy, tc=ty, fmt=lambda v: f"${v:.1f}$", fs=26)
rect(c, X0 + (pos + 1) * CELL, OY, CELL, CELL, fc="none", ec=OCHRE, lw=6, z=9)
for xx in (X0 + pos * CELL, X0 + (pos + 3) * CELL):
    c.ax.plot([xx, X0 + (pos + 1) * CELL + (CELL if xx > X0 + pos * CELL + 1 else 0)], [Y0 + CELL, OY],
              color=OCHRE, lw=2.4, zorder=1)
c.text(X0 + 5 * CELL, OY + CELL + 50, T("averaged"), fs=28)

# right: 2-D, 5x5 box average on the tile
S, RX = 340, 1300 + 330
B = corr(G, np.ones((5, 5)) / 25)
for j, (img, title) in enumerate(((G, "tile"), (B, "5×5 average"))):
    xx = RX + j * (S + 200)
    c.ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(xx, xx + S, Y0 + 60 + S, Y0 + 60), zorder=2,
                interpolation="nearest")
    rect(c, xx, Y0 + 60, S, S, fc="none", lw=2.5, z=3)
    c.text(xx + S / 2, Y0 + 10, T(title), fs=28)
harrow(c, (RX + S + 30, Y0 + 60 + S / 2), (RX + S + 170, Y0 + 60 + S / 2), lw=3.2)
c.text(RX + S + 100, Y0 + 60 + S / 2 - 40, r"$\star\, W$", fs=30)
c.save("s4-web-blur-average", OUT)
