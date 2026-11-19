"""s4-spatial-step1/2: the spatial half of s4-tabular-vs-spatial-v3 as two click-through frames on one canvas
(so nothing moves between clicks), matching s4-tabular-steps.
  step1: a 16 x 16 window of the EuroSAT road tile
  step2: + 'not equal' and the same pixels shuffled into a random order (the picture is gone)"""
import sys
sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, "/mnt/user-data/outputs/figs")
import numpy as np
from PIL import Image
from s34_common import Canvas, grid, grey_cells, MUTED, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0
P = G[12:28, 16:32]
rng = np.random.default_rng(0)
Q = P.flatten()[rng.permutation(256)].reshape(16, 16)
CELL, X1 = 32, 140
X2 = X1 + 16 * CELL + 360

for step in (1, 2):
    c = Canvas(1800, 880)
    fp, _ = grey_cells(P, 0, 1)
    grid(c, X1, 180, P, CELL, fcs=fp, show=False)
    c.text(X1 + 8 * CELL, 110, T("image window"), fs=32)
    c.text(X1 + 8 * CELL, 180 + 16 * CELL + 60, r"$16 \times 16$", fs=24, color=MUTED)
    if step == 2:
        fq, _ = grey_cells(Q, 0, 1)
        grid(c, X2, 180, Q, CELL, fcs=fq, show=False)
        c.text(X2 + 8 * CELL, 110, T("same pixels, reordered"), fs=32)
        c.text(X1 + 16 * CELL + 180, 180 + 8 * CELL, r"$\neq$", fs=60)
        c.text(X2 + 8 * CELL, 180 + 16 * CELL + 60, r"$16 \times 16$", fs=24, color=MUTED)
    c.save(f"s4-spatial-step{step}", OUT)
