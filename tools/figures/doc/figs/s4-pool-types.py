"""s4-pool-types: the three pooling types on the same 4x4 map (the s4-max-pool numbers), as three separate figures.
  s4-pool-max      2x2 max pooling, stride 2 -> 2x2 (largest value per window; one colour per window)
  s4-pool-avg      2x2 average pooling, stride 2 -> 2x2 (mean per window)
  s4-pool-global   global average pooling -> 1x1 (mean of the whole map)"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, grey_cells, rect, harrow, BLUE, TEAL, PLUM, OCHRE, OUT, MUTED

H = np.array([[.02, .19, .19, .02], [.02, .19, .19, .02], [.02, .75, .02, .02], [.75, .02, .02, .02]])
CELL = 120
IX, IY = 60, 80
cols = [[BLUE, TEAL], [PLUM, OCHRE]]


def fig(stem, M, op, code, glob=False):
    c = Canvas(1640, 680)
    fcs, tcs = grey_cells(H, 0, 1)
    grid(c, IX, IY, H, CELL, fcs=fcs, tc=tcs, fmt="{:.2f}", fs=22)
    n = M.shape[0]
    OX, OY = 1260 + (CELL / 2 if glob else 0), IY + 2 * CELL - n * CELL / 2
    fo, to = grey_cells(M, 0, 1)
    grid(c, OX, OY, M, CELL, fcs=fo, tc=to, fmt="{:.2f}", fs=22)
    if glob:
        rect(c, IX + 4, IY + 4, 4 * CELL - 8, 4 * CELL - 8, fc="none", ec=OCHRE, lw=7, z=8)
        rect(c, OX + 4, OY + 4, CELL - 8, CELL - 8, fc="none", ec=OCHRE, lw=7, z=8)
    else:
        for a in range(2):
            for b in range(2):
                col = cols[a][b]
                x, y = IX + 2 * b * CELL, IY + 2 * a * CELL
                rect(c, x + 4, y + 4, 2 * CELL - 8, 2 * CELL - 8, fc="none", ec=col, lw=7, z=8)
                rect(c, OX + b * CELL + 4, OY + a * CELL + 4, CELL - 8, CELL - 8, fc="none", ec=col, lw=7, z=8)
    harrow(c, (IX + 4 * CELL + 60, IY + 2 * CELL), (OX - 60, IY + 2 * CELL), color="#4a4a4a", lw=4, head=30)
    mx = (IX + 4 * CELL + OX) / 2
    c.text(mx, IY + 2 * CELL - 50, op, fs=34)
    c.text(mx, IY + 2 * CELL + 50, code, fs=22, color=MUTED)
    c.text(IX + 2 * CELL, IY + 4 * CELL + 50, r"$4 \times 4$", fs=24, color=MUTED)
    c.text(OX + n * CELL / 2, OY + n * CELL + 50, rf"${n} \times {n}$", fs=24, color=MUTED)
    c.save(stem, OUT)


fig("s4-pool-max", H.reshape(2, 2, 2, 2).max(axis=(1, 3)), r"$\max$", r"$\mathtt{MaxPool2d(2)}$")
fig("s4-pool-avg", H.reshape(2, 2, 2, 2).mean(axis=(1, 3)), r"$\mathrm{mean}$", r"$\mathtt{AvgPool2d(2)}$")
fig("s4-pool-global", np.array([[H.mean()]]), r"$\mathrm{mean\ of\ all}$", r"$\mathtt{AdaptiveAvgPool2d(1)}$", glob=True)
print("ok")
