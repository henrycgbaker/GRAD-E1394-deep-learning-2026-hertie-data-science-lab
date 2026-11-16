"""s4-channels-e2e-line: the two-kernel end-to-end figure (s4-channels-in-out-e2e) redrawn in the look of the
'from map to activation' maps figure: the input is a 0/1 image drawn in black and white, the kernels and every map
are on the shared diverging scale (red +, white 0, blue -).
Input: a 5 x 5 image with a vertical line (column 3), the same in all three channels R, G, B (outlines in the R/G/B
tints). Kernel 1: a vertical-line detector (-1 +2 -1 in every row of every slice). Kernel 2: a horizontal-line
detector (the same turned 90 degrees). Per kernel: X star W_o -> + b_o -> z_o -> ReLU -> h_o; h_1, h_2 stacked = H.
The line shows in the matrices: kernel 1's maps are strongly positive down the middle column and its activation map
keeps exactly that column; kernel 2 finds nothing (all zeros, then below zero after the bias, then 0)."""
from s4_web_common import *

ACT = "#b3302f"
COL = [TERRA, SAGE, BLUE]
N = 5
X = np.zeros((N, N), int)
X[:, 2] = 1
Xs = [X, X, X]
V = np.array([[-1, 2, -1]] * 3)
Wk = [[V, V, V], [V.T, V.T, V.T]]
S = [sum(corr(x, w) for x, w in zip(Xs, W)) for W in Wk]
bs = [-3, -1]
Zs = [s + b for s, b in zip(S, bs)]
Hs = [np.maximum(z, 0) for z in Zs]
M = S[0].shape[0]
LIM = float(max(np.abs(m).max() for m in S + Zs))
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
off = 40


def under(c, x, y, sym, dims, extra=None):
    c.text(x, y + 55, sym, fs=36)
    c.text(x, y + 115, dims, fs=23, color=MUTED)
    if extra:
        c.text(x, y + 170, extra, fs=26, color=MUTED)


c = Canvas(4450, 1500)
MID = 750
CELL = 70
LX = 150
fx, tx = grey_cells(X, 0, 1)
for k in (2, 1, 0):
    grid(c, LX + k * off, MID - N * CELL / 2 + 40 - k * off, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=24, z=12 - 3 * k,
         show=(k == 0), outline=COL[k], outline_lw=5)
under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$", r"$C_{\mathrm{in}} = 3$")
KX, KC, BC, GAP = 1080, 62, 106, 270
ys = [390, 1090]
TYT = 70
for o, y in enumerate(ys):
    harrow(c, (LX + N * CELL + 2 * off + 90, MID + (y - MID) * 0.3), (KX - 160, y), lw=3)
    c.text(KX - 90, y, r"$\star$", fs=48)
    for k in (2, 1, 0):
        grid(c, KX + k * off, y - 1.5 * KC + 40 - k * off, Wk[o][k], KC, fcs=dcol(Wk[o][k], 2), fmt=SG, fs=19,
             z=12 - 3 * k, show=(k == 0), outline=COL[k], outline_lw=5)
    under(c, KX + 1.5 * KC, y + 1.5 * KC + 40, rf"$W_{o + 1}$", r"$3 \times 3 \times 3$")
    c.text(KX + 3 * KC + 2 * off + 100, y, r"$=$", fs=50)
    x0 = KX + 3 * KC + 2 * off + 200
    grid(c, x0, y - M * BC / 2, S[o], BC, fcs=dcol(S[o], LIM), fmt=SG, fs=24)
    under(c, x0 + M * BC / 2, y + M * BC / 2, rf"$X \star W_{o + 1}$", rf"${M} \times {M}$")
    cols_x = [x0]
    for Mx, sym, lab, sub, col in ((Zs[o], rf"$z_{o + 1}$", rf"$+\ b_{o + 1}$", rf"$b_{o + 1} = {bs[o]}$", BLUE),
                                   (Hs[o], rf"$h_{o + 1}$", r"$g$", r"$\mathrm{ReLU}$", ACT)):
        x1 = x0 + M * BC + GAP
        harrow(c, (x0 + M * BC + 45, y), (x1 - 45, y), lw=3)
        c.text(x1 - GAP / 2, y - 45, lab, fs=30, color=col)
        c.text(x1 - GAP / 2, y + 45, sub, fs=23, color=col)
        grid(c, x1, y - M * BC / 2, Mx, BC, fcs=dcol(Mx, LIM), fmt=SG, fs=24)
        under(c, x1 + M * BC / 2, y + M * BC / 2, sym, rf"${M} \times {M}$")
        x0 = x1
        cols_x.append(x1)
    harrow(c, (x0 + M * BC + 50, y), (x0 + M * BC + 330, MID + (y - MID) * 0.3), lw=3)
    if o == 0:
        for xx, t in zip(cols_x, ("weighted sums", r"$\mathrm{pre}$-$\mathrm{activations}$", "activations")):
            c.text(xx + M * BC / 2, TYT, t if t.startswith("$") else T(t), fs=30)
OX = x0 + M * BC + 400
for k in (1, 0):
    grid(c, OX + k * off, MID - M * BC / 2 + 20 - k * off, Hs[k], BC, fcs=dcol(Hs[k], LIM), fmt=SG, fs=24,
         z=10 - 4 * k, show=(k == 0))
under(c, OX + M * BC / 2, MID + M * BC / 2 + 20, r"$H$", rf"$2 \times {M} \times {M}$", r"$C_{\mathrm{out}} = 2$")
pass  # dkey(c, OX + M * BC / 2, MID + M * BC / 2 + 250)
c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
c.text(KX + 1.5 * KC + off, TYT, T("kernels"), fs=30)
c.text(OX + M * BC / 2 + off / 2, TYT, T("output channels"), fs=30)
c.save("s4-channels-e2e-line", OUT)

