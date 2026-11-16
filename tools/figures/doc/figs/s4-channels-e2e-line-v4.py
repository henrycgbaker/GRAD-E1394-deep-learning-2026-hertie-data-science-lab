"""s4-channels-e2e-line-v4 (script s4-channels-e2e-line-v4.py): the two-kernel figure with one more stage: per kernel, the
C_in = 3 per-channel maps X_c star W_{o,c} as a stack (outlined in the channel colours), then summed over c into
the weighted sums X star W_o. Only the two-kernel figure is written.
From s4-channels-e2e-line-rgb-win: as s4-channels-e2e-line-rgb, plus the followed window in gold (top-left 3 x 3 window
on the input, its cell in the weighted sums, pre-activation and activation). Writes s4-one-kernel-e2e-line-v2 and
s4-channels-e2e-line-v3.
Original docstring: s4-channels-e2e-line-rgb: the two end-to-end channel figures on the vertical-line image, with the INPUT channels
and the KERNEL SLICES coloured by channel (R terra, G sage, B blue; depth of colour = size of the value), and
everything from the weighted sums onwards on the diverging heat-map scale (red +, white 0, blue -).
  s4-one-kernel-e2e-line     one kernel: rows c = 1, 2, 3 (X_c star W_c), added, + b -> Z, ReLU -> H
  s4-channels-e2e-line-v2    two kernels (vertical- and horizontal-line detectors): per kernel X star W_o -> + b_o
                             -> z_o -> ReLU -> h_o; h_1, h_2 stacked = H
Image: 5 x 5, a vertical line in column 3, the same in all three channels."""
from s4_web_common import *

ACT = "#b3302f"
COL = [TERRA, SAGE, BLUE]
N = 5
X = np.zeros((N, N), int)
X[:, 2] = 1
V = np.array([[-1, 2, -1]] * 3)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
off = 40


def gold(c, x, y, w, lw=6, z=20):
    rect(c, x, y, w, w, fc="none", ec=OCHRE, lw=lw, z=z)


def xcol(c_):            # image channel: 1 = strong channel colour, 0 = white
    return [[tint(COL[c_], 0.8) if v else "white" for v in row] for row in X]


def wcol(W, c_):         # kernel slice: one hue, lightest = most negative
    lo, hi = W.min(), W.max()
    return [[tint(COL[c_], 0.15 + 0.65 * (v - lo) / (hi - lo)) for v in row] for row in W]


def under(c, x, y, sym, dims, extra=None):
    c.text(x, y + 55, sym, fs=36)
    c.text(x, y + 115, dims, fs=23, color=MUTED)
    if extra:
        c.text(x, y + 170, extra, fs=26, color=MUTED)


def xstack(c, x, ytop, cell):
    for k in (2, 1, 0):
        grid(c, x + k * off, ytop - k * off, X, cell, fcs=xcol(k), fmt="{:d}", fs=24, z=12 - 3 * k, show=(k == 0))
    gold(c, x, ytop, 3 * cell, lw=7)


def wstack(c, x, ytop, W, cell):
    for k in (2, 1, 0):
        grid(c, x + k * off, ytop - k * off, W, cell, fcs=wcol(W, k), fmt=SG, fs=19, z=12 - 3 * k, show=(k == 0))


def steps(c, x0, y, S, b, BC, GAP, LIM, names, blab):
    """sum grid at x0, then + b -> Z, g -> H. returns (list of column x, H)."""
    M = S.shape[0]
    Z = S + b
    H = np.maximum(Z, 0)
    grid(c, x0, y - M * BC / 2, S, BC, fcs=dcol(S, LIM), fmt=SG, fs=24)
    gold(c, x0, y - M * BC / 2, BC)
    under(c, x0 + M * BC / 2, y + M * BC / 2, names[0], rf"${M} \times {M}$")
    xs = [x0]
    for Mx, sym, lab, sub, col in ((Z, names[1], rf"$+\ {blab}$", rf"${blab} = {b}$", BLUE),
                                   (H, names[2], r"$g$", r"$\mathrm{ReLU}$", ACT)):
        x1 = x0 + M * BC + GAP
        harrow(c, (x0 + M * BC + 45, y), (x1 - 45, y), lw=3)
        c.text(x1 - GAP / 2, y - 45, lab, fs=30, color=col)
        c.text(x1 - GAP / 2, y + 45, sub, fs=23, color=col)
        grid(c, x1, y - M * BC / 2, Mx, BC, fcs=dcol(Mx, LIM), fmt=SG, fs=24)
        gold(c, x1, y - M * BC / 2, BC)
        under(c, x1 + M * BC / 2, y + M * BC / 2, sym, rf"${M} \times {M}$")
        x0 = x1
        xs.append(x1)
    return xs, H


TYT = 70
# ------------------------------------------------------------------ one kernel
def one_kernel():
    parts = [corr(X, V) for _ in range(3)]
    S = sum(parts)
    b = -3
    LIM = float(max(np.abs(S).max(), np.abs(S + b).max()))
    M = S.shape[0]
    CELL, PC, BC, GAP = 70, 58, 100, 270
    c = Canvas(4500, 1500)
    MID = 760
    LX = 140
    xstack(c, LX, MID - N * CELL / 2 + 40, CELL)
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$", r"$C = 3$")
    c.text(LX + N * CELL + 2 * off + 70, MID + 40, r"$\star$", fs=52)
    WX = LX + N * CELL + 2 * off + 150
    wstack(c, WX, MID - 1.5 * CELL + 40, V, CELL)
    under(c, WX + 1.5 * CELL, MID + 1.5 * CELL + 40, r"$W$", r"$3 \times 3 \times 3$", r"$C = 3$")
    c.text(WX + 3 * CELL + 2 * off + 80, MID + 40, r"$=$", fs=52)
    RX = WX + 3 * CELL + 2 * off + 330
    ys = [150, 150 + 420, 150 + 840]
    for k in range(3):
        y0 = ys[k]
        yc = y0 + N * PC / 2
        c.text(RX - 40, yc, rf"$c = {k + 1}$", fs=28, color=COL[k], ha="right")
        grid(c, RX, y0, X, PC, fcs=xcol(k), fmt="{:d}", fs=21)
        gold(c, RX, y0, 3 * PC, lw=5)
        gold(c, RX + (N + 3) * PC + 220, yc - M * PC / 2, PC, lw=5)
        c.text(RX + N * PC + 55, yc, r"$\star$", fs=46)
        grid(c, RX + N * PC + 110, yc - 1.5 * PC, V, PC, fcs=wcol(V, k), fmt=SG, fs=19)
        c.text(RX + (N + 3) * PC + 165, yc, r"$=$", fs=46)
        grid(c, RX + (N + 3) * PC + 220, yc - M * PC / 2, parts[k], PC, fcs=dcol(parts[k], LIM), fmt=SG, fs=19)
    PX = RX + (N + 3) * PC + 220 + M * PC / 2
    for a, b_ in ((0, 1), (1, 2)):
        c.text(PX, (ys[a] + ys[b_]) / 2 + N * PC / 2, r"$+$", fs=42)
    OX = PX + M * PC / 2 + 230
    yb = ys[1] + N * PC / 2
    c.text(OX - 105, yb, r"$=$", fs=52)
    xs, _ = steps(c, OX, yb, S, b, BC, GAP, LIM, (r"$X \star W$", r"$Z$", r"$H = g(Z)$"), "b")
    for xx, t in zip(xs, ("weighted sum", r"$\mathrm{pre}$-$\mathrm{activation}$", "activation map")):
        c.text(xx + M * BC / 2, TYT, t if t.startswith("$") else T(t), fs=30)
    pass  # dkey(c, xs[-1] + M * BC / 2, yb + M * BC / 2 + 190)
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(WX + 1.5 * CELL + off, TYT, T("kernel"), fs=30)
    c.text(RX + N * PC / 2, TYT, T("input"), fs=30)
    c.text(RX + N * PC + 110 + 1.5 * PC, TYT, T("kernel slice"), fs=30)
    c.save("s4-one-kernel-e2e-line-v2", OUT)


# ------------------------------------------------------------------ two kernels
def two_kernels():
    Wk = [V, V.T]
    S = [3 * corr(X, W) for W in Wk]
    bs = [-3, -1]
    LIM = float(max(max(np.abs(s).max(), np.abs(s + b).max()) for s, b in zip(S, bs)))
    M = S[0].shape[0]
    CELL, KC, BC, GAP = 70, 62, 106, 270
    PC2 = 80
    c = Canvas(5150, 1500)
    MID = 750
    LX = 150
    xstack(c, LX, MID - N * CELL / 2 + 40, CELL)
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$", r"$C_{\mathrm{in}} = 3$")
    KX = 1080
    ys = [390, 1090]
    Hs = []
    for o, y in enumerate(ys):
        harrow(c, (LX + N * CELL + 2 * off + 90, MID + (y - MID) * 0.3), (KX - 160, y), lw=3)
        c.text(KX - 90, y, r"$\star$", fs=48)
        wstack(c, KX, y - 1.5 * KC + 40, Wk[o], KC)
        under(c, KX + 1.5 * KC, y + 1.5 * KC + 40, rf"$W_{o + 1}$", r"$3 \times 3 \times 3$")
        c.text(KX + 3 * KC + 2 * off + 100, y, r"$=$", fs=50)
        px = KX + 3 * KC + 2 * off + 200          # per-channel maps, stacked: c = 1 in front
        P = [corr(X, Wk[o]) for _ in range(3)]
        for k in (2, 1, 0):
            grid(c, px + k * off, y - M * PC2 / 2 + 20 - k * off, P[k], PC2, fcs=dcol(P[k], LIM), fmt=SG, fs=20,
                 z=10 - 4 * k, show=(k == 0), outline=COL[k], outline_lw=4)
        gold(c, px, y - M * PC2 / 2 + 20, PC2, lw=5, z=30)
        under(c, px + M * PC2 / 2 + off, y + M * PC2 / 2 + 20, rf"$X_c \star W_{{{o + 1},c}}$", r"$3 \times 3 \times 3$")
        ax0 = px + M * PC2 + 2 * off + 40
        harrow(c, (ax0, y), (ax0 + 170, y), lw=3)
        c.text(ax0 + 85, y - 48, r"$\Sigma_c$", fs=34)
        if o == 0:
            c.text(px + M * PC2 / 2 + off, TYT, r"$\mathrm{per}$-$\mathrm{channel\ maps}$", fs=30)
        x0 = ax0 + 230
        xs, H = steps(c, x0, y, S[o], bs[o], BC, GAP, LIM,
                      (rf"$X \star W_{o + 1}$", rf"$z_{o + 1}$", rf"$h_{o + 1}$"), rf"b_{o + 1}")
        Hs.append(H)
        harrow(c, (xs[-1] + M * BC + 50, y), (xs[-1] + M * BC + 330, MID + (y - MID) * 0.3), lw=3)
        if o == 0:
            for xx, t in zip(xs, ("weighted sums", r"$\mathrm{pre}$-$\mathrm{activations}$", "activations")):
                c.text(xx + M * BC / 2, TYT, t if t.startswith("$") else T(t), fs=30)
    OX = xs[-1] + M * BC + 400
    for k in (1, 0):
        grid(c, OX + k * off, MID - M * BC / 2 + 20 - k * off, Hs[k], BC, fcs=dcol(Hs[k], LIM), fmt=SG, fs=24,
             z=10 - 4 * k, show=(k == 0))
    gold(c, OX, MID - M * BC / 2 + 20, BC)
    under(c, OX + M * BC / 2, MID + M * BC / 2 + 20, r"$H$", rf"$2 \times {M} \times {M}$", r"$C_{\mathrm{out}} = 2$")
    pass  # dkey(c, OX + M * BC / 2, MID + M * BC / 2 + 250)
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(KX + 1.5 * KC + off, TYT, T("kernels"), fs=30)
    c.text(OX + M * BC / 2 + off / 2, TYT, T("output channels"), fs=30)
    c.save("s4-channels-e2e-line-v4", OUT)


two_kernels()
