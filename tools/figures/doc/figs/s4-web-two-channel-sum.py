"""s4-web-two-channel-sum (after d2l.ai 7.4, numbers as there): with two input channels, each channel is
cross-correlated with its own kernel slice and the two results are ADDED into one output map.
Top-left windows and the output entry they make in gold; the arithmetic for that entry written underneath."""
from s4_web_common import *

X1 = np.arange(9).reshape(3, 3)
X2 = np.arange(1, 10).reshape(3, 3)
W1 = np.array([[0, 1], [2, 3]])
W2 = np.array([[1, 2], [3, 4]])
A, B = corr(X1, W1), corr(X2, W2)
Y = A + B

c = Canvas(2450, 1100)
CELL = 90
rows = [(X1, W1, A, "channel 1"), (X2, W2, B, "channel 2")]
XX, KX, PX = 330, 810, 1210
for r, (X, W, P, name) in enumerate(rows):
    y = 160 + r * 420
    fx, tx = grey_cells(X, 0, 9)
    grid(c, XX, y, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=28)
    rect(c, XX, y, 2 * CELL, 2 * CELL, fc="none", ec=OCHRE, lw=6, z=9)
    c.text(XX - 30, y + 1.5 * CELL, T(name), fs=26, color=MUTED, ha="right")
    c.text(XX + 3 * CELL + 120, y + 1.5 * CELL, r"$\star$", fs=46)
    grid(c, KX, y + CELL / 2, W, CELL, fcs=kcol(W, 0, 4), fmt="{:d}", fs=28)
    c.text(KX + 2 * CELL + 110, y + 1.5 * CELL, r"$=$", fs=44)
    grid(c, PX, y + CELL / 2, P, CELL, fcs=pcol(P, 120), fmt="{:d}", fs=28)
    rect(c, PX, y + CELL / 2, CELL, CELL, fc="none", ec=OCHRE, lw=6, z=9)
# plus, then the sum
c.text(PX + CELL, 160 + 3 * CELL + 65, r"$+$", fs=50)
SX, SY = PX + 2 * CELL + 380, 160 + 210 + CELL / 2 - CELL
harrow(c, (PX + 2 * CELL + 50, SY + CELL), (SX - 50, SY + CELL), lw=3.2)
c.text((PX + 2 * CELL + SX) / 2, SY + CELL - 40, T("add"), fs=26)
grid(c, SX, SY - 25, Y, 125, fcs=pcol(Y, 120), fmt="{:d}", fs=28)
rect(c, SX, SY - 25, 125, 125, fc="none", ec=OCHRE, lw=6, z=9)
labels(c, XX + 1.5 * CELL, 160, 160 + 420 + 3 * CELL, "input", r"$X$", r"$2 \times 3 \times 3$")
labels(c, KX + CELL, 160 + CELL / 2, 160 + 420 + 2.5 * CELL, "kernel", r"$W$", r"$2 \times 2 \times 2$")
labels(c, SX + 125, SY - 25, SY - 25 + 250, "feature map", r"$X \star W$", r"$2 \times 2$")
c.text(1250, 1040, r"$56 = (0\cdot0 + 1\cdot1 + 3\cdot2 + 4\cdot3) + (1\cdot1 + 2\cdot2 + 4\cdot3 + 5\cdot4)$",
       fs=28, color=MUTED)
c.save("s4-web-two-channel-sum", OUT)
print(A, B, Y)
