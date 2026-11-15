"""s4-multichannel-e2e: the whole convolutional layer for one kernel, end to end, with C = 3 input channels.
Rows c = 1, 2, 3 (R, G, B tints): each input channel X_c is cross-correlated with its own kernel slice W_c.
The three per-channel results are ADDED into one map of weighted sums; + b (blue) gives the pre-activation Z;
g = ReLU (red) gives the activation map H. Maps after the sum are on the shared diverging scale (red +, white 0,
blue -); the top-left window and its cell are followed in gold. Small integers chosen (seeded search) so that Z has
both signs and the ReLU visibly removes the negatives."""
from s4_web_common import *

ACT = "#b3302f"
COL = [TERRA, SAGE, BLUE]
xc = lambda X, W: np.array([[(X[i:i + 2, j:j + 2] * W).sum() for j in range(2)] for i in range(2)])  # noqa: E731
rng = np.random.default_rng(5)
b = -1
while True:
    Xs = [rng.integers(0, 3, size=(3, 3)) for _ in range(3)]
    Ws = [rng.integers(-1, 2, size=(2, 2)) for _ in range(3)]
    parts = [xc(X, W) for X, W in zip(Xs, Ws)]
    S = sum(parts)
    Z = S + b
    if (Z > 0).sum() == 2 and (Z < 0).sum() == 2 and Z[0, 0] > 1 and all(np.abs(W).sum() >= 2 for W in Ws) \
            and np.abs(Z).max() <= 5 and all(np.abs(p).max() <= 4 for p in parts):
        break
H = np.maximum(Z, 0)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
LIM = float(max(np.abs(S).max(), np.abs(Z).max()))


def hl(n, m, rows, cols, col):
    return [[tint(col, 0.4) if (i in rows and j in cols) else "white" for j in range(m)] for i in range(n)]


CELL = 78
c = Canvas(2480, 1230)
RX = 230
ys = [170, 510, 850]
MID = ys[1] + 1.5 * CELL
for k in range(3):
    y0 = ys[k]
    c.text(RX - 40, y0 + 1.5 * CELL, rf"$c = {k + 1}$", fs=28, color=COL[k], ha="right")
    grid(c, RX, y0, Xs[k], CELL, fcs=hl(3, 3, (0, 1), (0, 1), COL[k]), fs=25)
    c.text(RX + 3 * CELL + 60, y0 + 1.5 * CELL, r"$\star$", fs=46)
    grid(c, RX + 3 * CELL + 120, y0 + 0.5 * CELL, Ws[k], CELL, fcs=hl(2, 2, (0, 1), (0, 1), COL[k]), fmt=SG, fs=23)
    c.text(RX + 5 * CELL + 180, y0 + 1.5 * CELL, r"$=$", fs=46)
    grid(c, RX + 5 * CELL + 240, y0 + 0.5 * CELL, parts[k], CELL, fcs=hl(2, 2, (0,), (0,), COL[k]), fmt=SG, fs=23)
PX = RX + 5 * CELL + 240 + CELL
for y in ((ys[0] + ys[1]) / 2 + 1.5 * CELL, (ys[1] + ys[2]) / 2 + 1.5 * CELL):
    c.text(PX, y, r"$+$", fs=42)
BC = 110
maps = [(S, "weighted sums", r"$X \star W$"), (Z, r"$\mathrm{pre}$-$\mathrm{activation}$", r"$Z$"),
        (H, "activation", r"$H = g(Z)$")]
ops = [(r"$=$", TEXT), (r"$+\ b$", BLUE), (r"$g$", ACT)]
mx = PX + CELL + 250
prev = PX + CELL
for k, (M, title, sym) in enumerate(maps):
    if k == 0:
        c.text((prev + mx) / 2, MID, ops[k][0], fs=50)
    else:
        harrow(c, (prev + 40, MID), (mx - 40, MID), lw=3)
        c.text((prev + mx) / 2, MID - 42, ops[k][0], fs=30, color=ops[k][1])
        if k == 1:
            c.text((prev + mx) / 2, MID + 42, rf"$b = {b}$", fs=23, color=BLUE)
    grid(c, mx, MID - BC, M, BC, fcs=dcol(M, LIM), fmt=SG, fs=28)
    rect(c, mx, MID - BC, BC, BC, fc="none", ec=OCHRE, lw=6, z=9)
    labels(c, mx + BC, MID - BC, MID + BC, title, sym, r"$2 \times 2$", fs=27)
    prev = mx + 2 * BC
    mx = prev + 230
TYT = 70
c.text(RX + 1.5 * CELL, TYT, T("input"), fs=29)
c.text(RX + 3 * CELL + 120 + CELL, TYT, T("kernel slice"), fs=29)
c.save("s4-multichannel-e2e", OUT)
print(Xs, Ws, parts, S, Z, H, sep="\n")
