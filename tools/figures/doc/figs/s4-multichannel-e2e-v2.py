"""s4-multichannel-e2e-v2: exactly s4-multichannel-xcorr-rgb-v2 (same numbers, same look, no heat map), continued to the right with the two remaining steps: + b gives the pre-activation Z, g = ReLU gives the activation map H. b = -150 so the ReLU has something to remove.
From s4-multichannel-xcorr-rgb-v2: v1 with column titles image | kernel | input | kernel slice | feature map, C = 3 under the stacks and rows labelled c = 1, 2, 3 (in the R, G, B tints).
v1: s4-multichannel-xcorr-rgb: s4-multichannel-xcorr redone with three input channels R, G, B (C = 3).
One kernel = three slices, one per channel. Each channel is cross-correlated with its own slice; the three results
are added into ONE feature map. Highlighted: the windows that give the top-left output.
Channel colours as in the tile-to-row figure (R terra, G sage, B blue); the summed output cell gold."""
from s4_web_common import *

Xs = [np.arange(9).reshape(3, 3) + k for k in range(3)]
Ws = [np.array([[0, 1], [2, 3]]) + k for k in range(3)]
COL = [TERRA, SAGE, BLUE]
NAME = ["R", "G", "B"]
xc = lambda X, W: np.array([[(X[i:i + 2, j:j + 2] * W).sum() for j in range(2)] for i in range(2)])  # noqa: E731
parts = [xc(X, W) for X, W in zip(Xs, Ws)]
Y = sum(parts)


def hl(n, m, rows, cols, col):
    return [[tint(col, 0.4) if (i in rows and j in cols) else "white" for j in range(m)] for i in range(n)]


CELL = 84
c = Canvas(4060, 1260)
MID = 660
# left: stacked tensors (B at the back, R in front)
off = 44
LX = 200
for k in (2, 1, 0):
    grid(c, LX + k * off, MID - 1.5 * CELL - k * off + 40, Xs[k], CELL, fcs=hl(3, 3, (0, 1), (0, 1), COL[k]), fs=26,
         z=10 - 3 * k, show=(k == 0))
    grid(c, LX + 490 + k * off, MID - CELL - k * off + 40, Ws[k], CELL, fcs=hl(2, 2, (0, 1), (0, 1), COL[k]), fs=26,
         z=10 - 3 * k, show=(k == 0))
c.text(LX + 410, MID + 40, r"$\star$", fs=52)
c.text(LX + 800, MID + 40, r"$=$", fs=52)
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 95, r"$X$", fs=36)
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 155, r"$3 \times 3 \times 3$", fs=23, color=MUTED)
c.text(LX + 490 + CELL, MID + CELL + 95, r"$W$", fs=36)
c.text(LX + 490 + CELL, MID + CELL + 155, r"$3 \times 2 \times 2$", fs=23, color=MUTED)
# middle: one row per channel
RX = 1260
ys = [150, 510, 870]
for k in range(3):
    y0 = ys[k]
    c.text(RX - 40, y0 + 1.5 * CELL, rf"$c = {k + 1}$", fs=28, color=COL[k], ha="right")
    grid(c, RX, y0, Xs[k], CELL, fcs=hl(3, 3, (0, 1), (0, 1), COL[k]), fs=26)
    c.text(RX + 3 * CELL + 60, y0 + 1.5 * CELL, r"$\star$", fs=48)
    grid(c, RX + 3 * CELL + 120, y0 + 0.5 * CELL, Ws[k], CELL, fcs=hl(2, 2, (0, 1), (0, 1), COL[k]), fs=26)
    c.text(RX + 5 * CELL + 180, y0 + 1.5 * CELL, r"$=$", fs=48)
    grid(c, RX + 5 * CELL + 240, y0 + 0.5 * CELL, parts[k], CELL, fcs=hl(2, 2, (0,), (0,), COL[k]), fs=24)
PX = RX + 5 * CELL + 240 + CELL
for y in ((ys[0] + ys[1]) / 2 + 1.5 * CELL, (ys[1] + ys[2]) / 2 + 1.5 * CELL):
    c.text(PX, y, r"$+$", fs=44)
# right: the sum
OX = PX + CELL + 260
c.text(OX - 110, MID - 20, r"$=$", fs=52)
BC = 120
grid(c, OX, MID - 20 - BC, Y, BC, fcs=hl(2, 2, (0,), (0,), OCHRE), fs=30)
c.text(OX + BC, MID - 20 + BC + 55, r"$X \star W$", fs=36)
c.text(OX + BC, MID - 20 + BC + 115, r"$2 \times 2$", fs=23, color=MUTED)
# column titles
TYT = 60
c.text(LX + 1.5 * CELL + off, TYT, T("image"), fs=30)
c.text(LX + 490 + CELL + off, TYT, T("kernel"), fs=30)
c.text(RX + 1.5 * CELL, TYT, T("input"), fs=30)
c.text(RX + 3 * CELL + 120 + CELL, TYT, T("kernel slice"), fs=30)
c.text(OX + BC, TYT, T("weighted sum"), fs=30)
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 210, r"$C = 3$", fs=26, color=MUTED)
c.text(LX + 490 + CELL, MID + CELL + 210, r"$C = 3$", fs=26, color=MUTED)
ACT = "#b3302f"
b = -150
Z = Y + b
H = np.maximum(Z, 0)
GAP = 300
yb = MID - 20
for k, (M, title, sym, lab, sub, col) in enumerate((
        (Z, r"$\mathrm{pre}$-$\mathrm{activation}$", r"$Z$", r"$+\ b$", rf"$b = {b}$", BLUE),
        (H, "activation map", r"$H = g(Z)$", r"$g$", r"$\mathrm{ReLU}$", ACT))):
    x0 = OX + (k + 1) * (2 * BC + GAP)
    harrow(c, (x0 - GAP + 50, yb), (x0 - 50, yb), lw=3)
    c.text(x0 - GAP / 2, yb - 45, lab, fs=32, color=col)
    c.text(x0 - GAP / 2, yb + 45, sub, fs=24, color=col)
    grid(c, x0, yb - BC, M, BC, fcs=hl(2, 2, (0,), (0,), OCHRE), fs=30,
         fmt=lambda v: f"${int(v)}$")
    c.text(x0 + BC, TYT, title if title.startswith("$") else T(title), fs=30)
    c.text(x0 + BC, yb + BC + 55, sym, fs=36)
    c.text(x0 + BC, yb + BC + 115, r"$2 \times 2$", fs=23, color=MUTED)
c.save("s4-multichannel-e2e-v2", OUT)
print(parts, Y)
