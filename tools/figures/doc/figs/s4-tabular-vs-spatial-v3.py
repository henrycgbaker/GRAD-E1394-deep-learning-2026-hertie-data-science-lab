"""s4-tabular-vs-spatial v3, split into two figures (s4-tabular-only-v3, s4-spatial-only-v3): the conceptual jump from tabular features to pixel features.
Left: one row of a data table, and the same row with its columns reordered: nothing is lost (=).
Right: an 8 x 8 patch of the tile, and the same pixels reordered: the picture is gone (not =).
Colour rule: image grey; tabular cells plain; text kept to titles, symbols and dims (the point goes in the caption)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from s34_common import Canvas, grid, grey_cells, rect, tint, OCHRE, MUTED, TEXT, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0
P = G[12:28, 16:32]
rng = np.random.default_rng(0)
Q = P.flatten()[rng.permutation(256)].reshape(16, 16)

c = Canvas(1180, 880)
# ---- left: tabular -------------------------------------------------------
cols = ["age", "income", "district", "household"]
vals = ["34", "52{,}000", "Mitte", "3"]
order = [2, 0, 3, 1]
CW, CH, X0 = 260, 90, 60


def row(y, idx):
    for k, j in enumerate(idx):
        x = X0 + k * CW
        rect(c, x, y, CW, CH, fc=tint(OCHRE, 0.18), lw=2)
        rect(c, x, y + CH, CW, CH, fc="white", lw=2)
        c.text(x + CW / 2, y + CH / 2, T(cols[j]), fs=24)
        c.text(x + CW / 2, y + 1.5 * CH, T(vals[j]), fs=26)


y1, y2 = 180, 520
row(y1, range(4))
row(y2, order)
c.text(X0 + 2 * CW, y1 - 70, T("tabular data: one row"), fs=32)
c.text(X0 + 2 * CW, (y1 + 2 * CH + y2) / 2, r"$=$", fs=60)
c.text(X0 + 2 * CW, y2 + 2 * CH + 70, T("columns reordered"), fs=24, color=MUTED)

c.save("s4-tabular-only-v3", OUT)

# ---- right: spatial ------------------------------------------------------
c = Canvas(1800, 880)
CELL, X1 = 32, 140
fp, _ = grey_cells(P, 0, 1)
fq, _ = grey_cells(Q, 0, 1)
grid(c, X1, 180, P, CELL, fcs=fp, show=False)
grid(c, X1 + 16 * CELL + 360, 180, Q, CELL, fcs=fq, show=False)
c.text(X1 + 8 * CELL, 110, T("image window"), fs=32)
c.text(X1 + 16 * CELL + 360 + 8 * CELL, 110, T("same pixels, columns reordered"), fs=32)
c.text(X1 + 16 * CELL + 180, 180 + 8 * CELL, r"$\neq$", fs=60)
c.text(X1 + 8 * CELL, 180 + 16 * CELL + 60, r"$16 \times 16$", fs=24, color=MUTED)
c.text(X1 + 16 * CELL + 360 + 8 * CELL, 180 + 16 * CELL + 60, r"$16 \times 16$", fs=24, color=MUTED)
c.save("s4-spatial-only-v3", OUT)
