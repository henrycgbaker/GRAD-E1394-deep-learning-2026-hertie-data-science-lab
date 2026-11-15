"""s4-channels-second-layer: the next layer reads the previous layer's output channels. Same look as
s4-channels-in-out-rgb-v2. Left: H, the two feature maps from that figure (h_1 yellow, h_2 purple), now the INPUT with
C_in = 2. Middle: five kernels of the second layer, each a stack of TWO slices (one per input channel, in the yellow
and purple tints); each gives one output map (here 1 x 1, because a 2 x 2 kernel fits a 2 x 2 map once), each in its
own colour. Right: the five maps stacked: C_out = 5. Kernel depth always equals the number of input channels."""
from s4_web_common import *

ICOL = [OCHRE, PLUM]
OCOL = [TEAL, SAGE, BLUE, TERRA, "#7a7f87"]
H1 = np.array([[119, 149], [209, 239]])
H2 = np.array([[15, 21], [33, 39]])
rng = np.random.default_rng(2)
K = [(rng.integers(0, 2, size=(2, 2)), rng.integers(0, 2, size=(2, 2))) for _ in range(5)]
outs = [int((H1 * a).sum() + (H2 * b_).sum()) for a, b_ in K]


def full(n, m, col, t=0.45):
    return [[tint(col, t)] * m for _ in range(n)]


c = Canvas(2700, 1560)
MID = 780
BC, off = 110, 44
LX = 150
grid(c, LX + off, MID - BC - off + 20, H2, BC, fcs=full(2, 2, ICOL[1]), fs=28, z=4, show=False)
grid(c, LX, MID - BC + 20, H1, BC, fcs=full(2, 2, ICOL[0]), fs=28, z=8)
c.text(LX + BC, MID + BC + 80, r"$H^{(1)}$", fs=36)
c.text(LX + BC, MID + BC + 140, r"$2 \times 2 \times 2$", fs=23, color=MUTED)
c.text(LX + BC, MID + BC + 195, r"$C_{\mathrm{in}} = 2$", fs=26, color=MUTED)
CELL, ko = 66, 34
KX = 1000
ys = [220 + i * 280 for i in range(5)]
OC = 100
for o, ((a, b_), y) in enumerate(zip(K, ys)):
    harrow(c, (LX + 2 * BC + off + 50, MID + (y - MID) * 0.25), (KX - 160, y), lw=2.6)
    c.text(KX - 90, y, r"$\star$", fs=44)
    grid(c, KX + ko, y - CELL - ko + 20, b_, CELL, fcs=full(2, 2, ICOL[1]), fs=22, z=4, show=False)
    grid(c, KX, y - CELL + 20, a, CELL, fcs=full(2, 2, ICOL[0]), fs=22, z=8)
    c.text(KX + 2 * CELL + ko + 90, y + 10, rf"$W^{{(2)}}_{o + 1}$", fs=30)
    ex = KX + 2 * CELL + ko + 220
    c.text(ex, y, r"$=$", fs=46)
    hx = ex + 90
    grid(c, hx, y - OC / 2, np.array([[outs[o]]]), OC, fcs=[[tint(OCOL[o], 0.5)]], fs=26)
    c.text(hx + OC + 70, y, rf"$h^{{(2)}}_{o + 1}$", fs=30, color=OCOL[o])
    harrow(c, (hx + OC + 150, y), (hx + OC + 420, MID + (y - MID) * 0.2), lw=2.6)
OX = hx + OC + 500
for o in (4, 3, 2, 1, 0):
    grid(c, OX + o * 30, MID - OC / 2 - o * 30 + 40, np.array([[outs[o]]]), OC, fcs=[[tint(OCOL[o], 0.5)]], fs=26,
         z=20 - 3 * o, show=(o == 0))
c.text(OX + OC / 2 + 20, MID + OC / 2 + 110, r"$H^{(2)}$", fs=36)
c.text(OX + OC / 2 + 20, MID + OC / 2 + 170, r"$5 \times 1 \times 1$", fs=23, color=MUTED)
c.text(OX + OC / 2 + 20, MID + OC / 2 + 225, r"$C_{\mathrm{out}} = 5$", fs=26, color=MUTED)
TYT = 70
c.text(LX + BC + off / 2, TYT, T("previous output"), fs=30)
c.text(KX + CELL + ko, TYT, T("5 kernels"), fs=30)
c.text(hx + OC / 2 + 30, TYT, T("feature maps"), fs=30)
c.text(OX + OC / 2 + 60, TYT, T("output channels"), fs=30)
c.save("s4-channels-second-layer", OUT)
print(K, outs)
