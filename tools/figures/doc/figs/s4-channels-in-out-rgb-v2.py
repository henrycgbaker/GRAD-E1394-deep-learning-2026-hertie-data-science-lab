"""s4-channels-in-out-rgb-v2: v1 with the output maps in yellow (h_1) and purple (h_2), and only the top-left window / top-left output cell highlighted, as in s4-multichannel-xcorr-rgb.
v1: s4-channels-in-out-rgb: s4-channels-in-out (C_in = 3, C_out = 2) redrawn in the look of s4-multichannel-xcorr-rgb,
with numbers. Left: the image X, three channels R, G, B stacked. Middle: two kernels W_1, W_2, each a stack of three
slices (one per input channel, in the R/G/B tints); each kernel, summed over the three channels, gives ONE feature
map: h_1 (plum) and h_2 (teal). Right: the two maps stacked = the layer's output, the next layer's channels.
W_1 and X are the same numbers as s4-multichannel-xcorr-rgb, so h_1 is that figure's result (119, 149, 209, 239)."""
from s4_web_common import *

COL = [TERRA, SAGE, BLUE]
OCOL = [OCHRE, PLUM]
Xs = [np.arange(9).reshape(3, 3) + k for k in range(3)]
W1 = [np.array([[0, 1], [2, 3]]) + k for k in range(3)]
W2 = [np.array([[1, 0], [0, 1]]), np.array([[0, 1], [1, 0]]), np.array([[1, 1], [0, 0]])]
xc = lambda X, W: np.array([[(X[i:i + 2, j:j + 2] * W).sum() for j in range(2)] for i in range(2)])  # noqa: E731
Hs = [sum(xc(X, W) for X, W in zip(Xs, Wk)) for Wk in (W1, W2)]


def full(n, m, col, t=0.4):
    return [[tint(col, t)] * m for _ in range(n)]


def hl(n, m, rows, cols, col, t=0.4):
    return [[tint(col, t) if (i in rows and j in cols) else "white" for j in range(m)] for i in range(n)]


CELL, off = 84, 44
c = Canvas(2560, 1300)
MID = 640
LX = 150
for k in (2, 1, 0):
    grid(c, LX + k * off, MID - 1.5 * CELL - k * off + 40, Xs[k], CELL, fcs=hl(3, 3, (0, 1), (0, 1), COL[k]), fs=26, z=10 - 3 * k,
         show=(k == 0))
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 95, r"$X$", fs=36)
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 155, r"$3 \times 3 \times 3$", fs=23, color=MUTED)
c.text(LX + 1.5 * CELL, MID + 1.5 * CELL + 210, r"$C_{\mathrm{in}} = 3$", fs=26, color=MUTED)
KX = 1000
ys = [330, 950]
BC = 110
for o, (Wk, y) in enumerate(zip((W1, W2), ys)):
    harrow(c, (LX + 3 * CELL + 2 * off + 50, MID + (y - MID) * 0.35), (KX - 160, y), lw=3)
    c.text(KX - 90, y, r"$\star$", fs=48)
    for k in (2, 1, 0):
        grid(c, KX + k * off, y - CELL - k * off + 40, Wk[k], CELL, fcs=full(2, 2, COL[k]), fs=26, z=10 - 3 * k,
             show=(k == 0))
    c.text(KX + CELL, y + CELL + 95, rf"$W_{o + 1}$", fs=36)
    c.text(KX + CELL, y + CELL + 160, r"$3 \times 2 \times 2$", fs=23, color=MUTED)
    c.text(KX + 2 * CELL + 2 * off + 110, y, r"$=$", fs=50)
    hx = KX + 2 * CELL + 2 * off + 220
    grid(c, hx, y - BC, Hs[o], BC, fcs=hl(2, 2, (0,), (0,), OCOL[o], 0.5), fs=28)
    c.text(hx + BC, y + BC + 55, rf"$h_{o + 1}$", fs=36, color=OCOL[o])
    c.text(hx + BC, y + BC + 120, r"$2 \times 2$", fs=23, color=MUTED)
    harrow(c, (hx + 2 * BC + 50, y), (hx + 2 * BC + 330, MID + (y - MID) * 0.3), lw=3)
OX = hx + 2 * BC + 400
grid(c, OX + off, MID - BC - off + 20, Hs[1], BC, fcs=hl(2, 2, (0,), (0,), OCOL[1], 0.5), fs=28, z=4, show=False)
grid(c, OX, MID - BC + 20, Hs[0], BC, fcs=hl(2, 2, (0,), (0,), OCOL[0], 0.5), fs=28, z=8)
c.text(OX + BC, MID + BC + 80, r"$H$", fs=36)
c.text(OX + BC, MID + BC + 140, r"$2 \times 2 \times 2$", fs=23, color=MUTED)
c.text(OX + BC, MID + BC + 195, r"$C_{\mathrm{out}} = 2$", fs=26, color=MUTED)
TYT = 70
c.text(LX + 1.5 * CELL + off, TYT, T("image"), fs=30)
c.text(KX + CELL + off, TYT, T("kernels"), fs=30)
c.text(hx + BC, TYT, T("feature maps"), fs=30)
c.text(OX + BC + off / 2, TYT, T("output channels"), fs=30)
c.save("s4-channels-in-out-rgb-v2", OUT)
print(Hs)
