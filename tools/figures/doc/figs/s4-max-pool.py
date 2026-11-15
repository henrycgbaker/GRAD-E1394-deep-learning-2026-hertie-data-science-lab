"""s4-max-pool: 2x2 max pooling with stride 2 turns a 4x4 map into a 2x2 map;
each output is the largest value in its window (one colour per window)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, grey_cells, rect, harrow, BLUE, TEAL, PLUM, OCHRE, OUT

H = np.array([[.02, .19, .19, .02], [.02, .19, .19, .02], [.02, .75, .02, .02], [.75, .02, .02, .02]])
M = H.reshape(2, 2, 2, 2).max(axis=(1, 3))
CELL = 120
c = Canvas(1640, 640)
IX, IY = 60, 80
fcs, tcs = grey_cells(H, 0, 1)
grid(c, IX, IY, H, CELL, fcs=fcs, tc=tcs, fmt="{:.2f}", fs=22)
OX, OY = 1260, 80 + CELL
fo, to = grey_cells(M, 0, 1)
grid(c, OX, OY, M, CELL, fcs=fo, tc=to, fmt="{:.2f}", fs=22)
cols = [[BLUE, TEAL], [PLUM, OCHRE]]
for a in range(2):
    for b in range(2):
        col = cols[a][b]
        x, y = IX + 2 * b * CELL, IY + 2 * a * CELL
        rect(c, x + 4, y + 4, 2 * CELL - 8, 2 * CELL - 8, fc="none", ec=col, lw=7, z=8)
        rect(c, OX + b * CELL + 4, OY + a * CELL + 4, CELL - 8, CELL - 8, fc="none", ec=col, lw=7, z=8)
harrow(c, (IX + 4 * CELL + 60, IY + 2 * CELL), (OX - 60, IY + 2 * CELL), color="#4a4a4a", lw=4, head=30)
c.text((IX + 4 * CELL + OX) / 2, IY + 2 * CELL - 50, r"$\max$", fs=34)
c.save("s4-max-pool", OUT)
