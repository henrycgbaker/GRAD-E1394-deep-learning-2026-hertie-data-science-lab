"""s4-image-to-row (house style; replaces s1-image-to-row.svg in S4): an 8 x 8 digit '7' flattened into ONE row of
64 numbers, drawn in full, so the first image row (terra) and the last (blue) are visibly just parts of one vector."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, rect, harrow, BLUE, TERRA, MUTED, TEXT, OUT

SEVEN = ["01222220", "00001220", "00000220", "00001210", "00002200", "00012100", "00022000", "00022000"]
INK = {"0": "#f5f7fa", "1": "#9aa5b1", "2": "#3e4c59"}
A = np.array([[int(v) for v in r] for r in SEVEN])
fc = [[INK[v] for v in r] for r in SEVEN]
T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731

c = Canvas(2720, 640)
CELL, X0, Y0 = 46, 60, 150
grid(c, X0, Y0, A, CELL, fcs=fc, show=False, ec="#ffffff", lw=1.2)
rect(c, X0, Y0, 8 * CELL, CELL, fc="none", ec=TERRA, lw=5, z=7)
rect(c, X0, Y0 + 7 * CELL, 8 * CELL, CELL, fc="none", ec=BLUE, lw=5, z=7)
c.text(X0 + 4 * CELL, Y0 - 55, r"$X:\ \mathrm{a\ \text{``}7\text{''}\ digit}$", fs=32)
c.text(X0 + 4 * CELL, Y0 + 8 * CELL + 50, r"$8 \times 8 = 64\ \mathrm{pixels}$", fs=26, color=MUTED)
mid = Y0 + 4 * CELL
a1, a2 = X0 + 8 * CELL + 30, X0 + 8 * CELL + 190
harrow(c, (a1, mid), (a2, mid), lw=4)
c.text((a1 + a2) / 2, mid - 40, T("flatten"), fs=28)
RC = 30
R0, RY = a2 + 30, mid - RC / 2
row = [INK[v] for r in SEVEN for v in r]
grid(c, R0, RY, np.zeros((1, 64)), RC, fcs=[row], show=False, ec="#c9ced6", lw=1.0, outline="#111111", outline_lw=2.6)
rect(c, R0, RY, 8 * RC, RC, fc="none", ec=TERRA, lw=5, z=7)
rect(c, R0 + 56 * RC, RY, 8 * RC, RC, fc="none", ec=BLUE, lw=5, z=7)
c.text(R0 + 32 * RC, RY - 50, T("one row"), fs=32)
c.text(R0 + 32 * RC, RY + RC + 55, r"$x$", fs=36)
c.text(R0 + 32 * RC, RY + RC + 108, r"$1 \times 64$", fs=26, color=MUTED)
c.text(R0 + 4 * RC, RY + RC + 45, T("pixels 1 to 8"), fs=24, color=TERRA)
c.text(R0 + 60 * RC, RY + RC + 45, T("pixels 57 to 64"), fs=24, color=BLUE)
c.save("s4-image-to-row", OUT)
