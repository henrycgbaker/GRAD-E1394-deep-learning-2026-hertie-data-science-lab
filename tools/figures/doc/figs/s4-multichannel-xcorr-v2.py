"""s4-multichannel-xcorr-v2: as s4-multichannel-xcorr, with column labels (input | kernel | input | kernel | output)
across the top and the star for the sliding multiply-and-add.
Original: cross-correlation with two input channels (after d2l.ai, Fig. 7.4.1).
Each channel is cross-correlated with its own kernel slice; the results are added.
Highlighted: the windows that give the top-left output 56 = (0*0+1*1+3*2+4*3) + (1*1+2*2+4*3+5*4)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, tint, BLUE, TEAL, OCHRE, TEXT, MUTED, OUT as _OUT
OUT = sys.argv[1] if len(sys.argv) > 1 else _OUT

X0 = np.arange(9).reshape(3, 3)
X1 = np.arange(1, 10).reshape(3, 3)
W0 = np.array([[0, 1], [2, 3]])
W1 = np.array([[1, 2], [3, 4]])
xc = lambda X, W: np.array([[(X[i:i + 2, j:j + 2] * W).sum() for j in range(2)] for i in range(2)])
Y = xc(X0, W0) + xc(X1, W1)
assert Y.tolist() == [[56, 72], [104, 120]]

CELL = 100
c = Canvas(2140, 1000)
c.ax.set_ylim(930, -70)


def hl(n, m, rows, cols, col):
    return [[tint(col, 0.35) if (i in rows and j in cols) else "white" for j in range(m)] for i in range(n)]


# left: the stacked tensors
off = 40
for X, d, colr, z in [(X1, off, TEAL, 3), (X0, 0, BLUE, 10)]:
    grid(c, 60 + d, 300 - d, X, CELL, fcs=hl(3, 3, (0, 1), (0, 1), colr), fs=30, z=z)
for W, d, colr, z in [(W1, off, TEAL, 3), (W0, 0, BLUE, 10)]:
    grid(c, 520 + d, 350 - d, W, CELL, fcs=hl(2, 2, (0, 1), (0, 1), colr), fs=30, z=z)
c.text(450, 450, r"$\star$", fs=56)
c.text(820, 450, r"$=$", fs=56)
# middle: per channel
for X, W, y0, colr in [(X1, W1, 90, TEAL), (X0, W0, 520, BLUE)]:
    grid(c, 920, y0, X, CELL, fcs=hl(3, 3, (0, 1), (0, 1), colr), fs=30)
    c.text(1290, y0 + 150, r"$\star$", fs=56)
    grid(c, 1360, y0 + 50, W, CELL, fcs=hl(2, 2, (0, 1), (0, 1), colr), fs=30)
c.text(1460, 455, r"$+$", fs=56)
c.text(1650, 455, r"$=$", fs=56)
grid(c, 1740, 335, Y, 130, fcs=hl(2, 2, (0,), (0,), OCHRE), fs=30)
c.text(195, 640, r"$X$", fs=38)
c.text(620, 590, r"$W$", fs=38)
c.text(1870, 640, r"$X \star W$", fs=38)
c.text(895, 140, r"$c = 2$", fs=28, color=TEAL, ha="right")
c.text(895, 570, r"$c = 1$", fs=28, color=BLUE, ha="right")
for x_, s_ in ((195, "input"), (620, "kernel"), (1070, "input"), (1460, "kernel"), (1870, "output")):
    c.text(x_, 15, rf"$\mathrm{{{s_}}}$", fs=28, color=MUTED)
c.save("s4-multichannel-xcorr-v2", OUT)
