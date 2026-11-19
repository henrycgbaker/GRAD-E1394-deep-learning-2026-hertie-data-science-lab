"""s4-pool-types-v2: as s4-pool-types, but each map is drawn as the front sheet of a stack of channels
(4 sheets fading out behind, offset up-right): pooling acts on every channel separately, so C stays C.
Dims read C x 4 x 4 -> C x 2 x 2 (or C x 1 x 1). Saved as s4-pool-{max,avg,global}-v2.
s4-pool-types: the three pooling types on the same 4x4 map (the s4-max-pool numbers), as three separate figures.
  s4-pool-max      2x2 max pooling, stride 2 -> 2x2 (largest value per window; one colour per window)
  s4-pool-avg      2x2 average pooling, stride 2 -> 2x2 (mean per window)
  s4-pool-global   global average pooling -> 1x1 (mean of the whole map)"""
import sys
sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, "/mnt/user-data/outputs/figs")
import numpy as np
from s34_common import Canvas, grid, grey_cells, rect, harrow, tint, BLUE, TEAL, PLUM, OCHRE, OUT, MUTED, EDGE

H = np.array([[.02, .19, .19, .02], [.02, .19, .19, .02], [.02, .75, .02, .02], [.75, .02, .02, .02]])
CELL = 120
IX, IY = 60, 190
NB, D = 4, 28


def stack(c, x, y, w, h):
    """NB sheets behind a map, offset up-right, fading out with depth."""
    for k in range(NB, 0, -1):
        t = k / (NB + 1)
        rect(c, x + k * D, y - k * D, w, h, fc=tint('#6b6b6b', 0.75 * (1 - t) + 0.08), ec=tint(EDGE, 0.85 * (1 - t) + 0.1), lw=2.6, z=1)

cols = [[BLUE, TEAL], [PLUM, OCHRE]]


def fig(stem, M, op, code, glob=False):
    c = Canvas(1780, 800)
    stack(c, IX, IY, 4 * CELL, 4 * CELL)
    fcs, tcs = grey_cells(H, 0, 1)
    grid(c, IX, IY, H, CELL, fcs=fcs, tc=tcs, fmt="{:.2f}", fs=22)
    n = M.shape[0]
    OX, OY = 1300 + (CELL / 2 if glob else 0), IY + 2 * CELL - n * CELL / 2
    stack(c, OX, OY, n * CELL, n * CELL)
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
    harrow(c, (IX + 4 * CELL + NB * D + 50, IY + 2 * CELL), (OX - 60, IY + 2 * CELL), color="#4a4a4a", lw=4, head=30)
    mx = (IX + 4 * CELL + NB * D + OX) / 2
    c.text(mx, IY + 2 * CELL - 50, op, fs=34)
    c.text(mx, IY + 2 * CELL + 50, code, fs=22, color=MUTED)
    c.text(IX + 2 * CELL, IY + 4 * CELL + 50, r"$C \times 4 \times 4$", fs=24, color=MUTED)
    c.text(OX + n * CELL / 2, OY + n * CELL + 50, rf"$C \times {n} \times {n}$", fs=24, color=MUTED)
    c.save(stem, OUT)


fig("s4-pool-max-v2", H.reshape(2, 2, 2, 2).max(axis=(1, 3)), r"$\max$", r"$\mathtt{MaxPool2d(2)}$")
fig("s4-pool-avg-v2", H.reshape(2, 2, 2, 2).mean(axis=(1, 3)), r"$\mathrm{mean}$", r"$\mathtt{AvgPool2d(2)}$")
fig("s4-pool-global-v2", np.array([[H.mean()]]), r"$\mathrm{mean\ of\ all}$", r"$\mathtt{AdaptiveAvgPool2d(1)}$", glob=True)
print("ok")
