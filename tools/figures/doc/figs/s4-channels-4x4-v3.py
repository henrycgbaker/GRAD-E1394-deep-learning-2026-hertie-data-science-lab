"""s4-channels-4x4-v3: as v2, with the first kernel's three slices made clearly different (a diagonal, a single 2, a row of 1s with a -1)
so it is obvious each kernel slice has its own weights. All numbers downstream change with them.
v2 note: s4-channels-4x4-v2: as s4-channels-4x4, but in_out_z / second_layer_z keep "feature maps" with a small grey
(pre-activation) under it, and the next layer reads H(1) = g(Z(1)) (ReLU leaves these all-positive sums unchanged).
Old note: s4-channels-4x4: the four channel figures redrawn with a 4 x 4 image, so every feature map is a full matrix
(3 x 3 after the first layer, 2 x 2 after the second). Same look as before, with small numbers (0-2 in the image, 0/1 kernels) so every sum is readable; numbers consistent
across all four:
  s4-multichannel-xcorr-rgb-v3   one kernel, C = 3: each channel with its slice, added into one 3 x 3 map
  s4-multichannel-e2e-v3         the same, continued: + b -> Z, g (ReLU) -> H
  s4-channels-in-out-rgb-v3      C_in = 3, C_out = 2: two kernels -> h_1 (yellow), h_2 (purple) -> stacked output
  s4-channels-second-layer-v2    the next layer: 5 kernels of 2 slices read H(1) -> five 2 x 2 maps, C_out = 5"""
from s4_web_common import *

ACT = "#b3302f"
COL = [TERRA, SAGE, BLUE]
OCOL = [OCHRE, PLUM]
OCOL2 = [TEAL, SAGE, BLUE, TERRA, "#7a7f87"]
N = 4
_rng = np.random.default_rng(4)
Xs = [_rng.integers(0, 3, size=(N, N)) for _ in range(3)]          # small numbers, so every sum stays readable
W1 = [np.array([[1, 0], [0, 1]]), np.array([[0, 0], [2, 0]]), np.array([[1, 1], [0, -1]])]   # v3: slices made clearly different
W2 = [np.array([[0, 1], [0, 1]]), np.array([[1, 0], [1, 0]]), np.array([[0, 0], [1, 1]])]


def xc(X, W):
    n = X.shape[0] - W.shape[0] + 1
    return np.array([[(X[i:i + 2, j:j + 2] * W).sum() for j in range(n)] for i in range(n)])


parts = [xc(X, W) for X, W in zip(Xs, W1)]
H1 = sum(parts)
H2 = sum(xc(X, W) for X, W in zip(Xs, W2))
M = H1.shape[0]


def hl(n, m, rows, cols, col, t=0.4):
    return [[tint(col, t) if (i in rows and j in cols) else "white" for j in range(m)] for i in range(n)]


def full(n, m, col, t=0.45):
    return [[tint(col, t)] * m for _ in range(n)]


def under(c, x, y, sym, dims, extra=None, col=TEXT):
    c.text(x, y + 55, sym, fs=36, color=col)
    c.text(x, y + 115, dims, fs=23, color=MUTED)
    if extra:
        c.text(x, y + 170, extra, fs=26, color=MUTED)


CELL, off = 74, 40


def stack(c, x, ytop, mats, cell, fcs_fn, fs=24):
    """front matrix top-left at (x, ytop); the others behind, up and to the right."""
    for k in range(len(mats) - 1, -1, -1):
        grid(c, x + k * off, ytop - k * off, mats[k], cell, fcs=fcs_fn(k), fs=fs, z=12 - 3 * k, show=(k == 0))


# ---------------------------------------------------------------- A and B: one kernel, per channel, (+ b, g)
def one_kernel(e2e):
    PC = 66                        # per-channel cells
    BC = 96                        # result cells
    c = Canvas(4350 if e2e else 3250, 1420)
    MID = 730
    LX = 140
    stack(c, LX, MID - N * CELL / 2 + 40, Xs, CELL, lambda k: hl(N, N, (0, 1), (0, 1), COL[k]))
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$", r"$C = 3$")
    c.text(LX + N * CELL + 2 * off + 70, MID + 40, r"$\star$", fs=52)
    WX = LX + N * CELL + 2 * off + 150
    stack(c, WX, MID - CELL + 40, W1, CELL, lambda k: full(2, 2, COL[k], 0.4))
    under(c, WX + CELL, MID + CELL + 40, r"$W$", r"$3 \times 2 \times 2$", r"$C = 3$")
    c.text(WX + 2 * CELL + 2 * off + 80, MID + 40, r"$=$", fs=52)
    RX = WX + 2 * CELL + 2 * off + 330
    ys = [150, 150 + 400, 150 + 800]
    for k in range(3):
        y0 = ys[k]
        yc = y0 + N * PC / 2
        c.text(RX - 40, yc, rf"$c = {k + 1}$", fs=28, color=COL[k], ha="right")
        grid(c, RX, y0, Xs[k], PC, fcs=hl(N, N, (0, 1), (0, 1), COL[k]), fs=22)
        c.text(RX + N * PC + 55, yc, r"$\star$", fs=46)
        grid(c, RX + N * PC + 110, yc - PC, W1[k], PC, fcs=full(2, 2, COL[k], 0.4), fs=22)
        c.text(RX + (N + 2) * PC + 165, yc, r"$=$", fs=46)
        grid(c, RX + (N + 2) * PC + 220, yc - M * PC / 2, parts[k], PC, fcs=hl(M, M, (0,), (0,), COL[k]), fs=22)
    PX = RX + (N + 2) * PC + 220 + M * PC / 2
    for a, b_ in ((0, 1), (1, 2)):
        c.text(PX, (ys[a] + ys[b_]) / 2 + N * PC / 2, r"$+$", fs=42)
    OX = PX + M * PC / 2 + 230
    yb = ys[1] + N * PC / 2
    c.text(OX - 105, yb, r"$=$", fs=52)
    grid(c, OX, yb - M * BC / 2, H1, BC, fcs=hl(M, M, (0,), (0,), OCHRE), fs=26)
    under(c, OX + M * BC / 2, yb + M * BC / 2, r"$X \star W$" if e2e else r"$Z$", rf"${M} \times {M}$")
    TYT = 70
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(WX + CELL + off, TYT, T("kernel"), fs=30)
    c.text(RX + N * PC / 2, TYT, T("input"), fs=30)
    c.text(RX + N * PC + 110 + PC, TYT, T("kernel slice"), fs=30)
    c.text(OX + M * BC / 2, TYT, T("weighted sum") if e2e else T("feature map"), fs=30)
    if not e2e:
        c.text(OX + M * BC / 2, TYT + 56, r"$(\mathrm{pre}$-$\mathrm{activation})$", fs=22, color=MUTED)
    if e2e:
        b = -int(np.sort(H1.ravel())[4])               # the median, so about half the map goes to zero or below
        Z = H1 + b
        Hh = np.maximum(Z, 0)
        GAP = 300
        for k, (Mx, title, sym, lab, sub, col) in enumerate((
                (Z, r"$\mathrm{pre}$-$\mathrm{activation}$", r"$Z$", r"$+\ b$", rf"$b = {b}$", BLUE),
                (Hh, "activation map", r"$H = g(Z)$", r"$g$", r"$\mathrm{ReLU}$", ACT))):
            x0 = OX + (k + 1) * (M * BC + GAP)
            harrow(c, (x0 - GAP + 50, yb), (x0 - 50, yb), lw=3)
            c.text(x0 - GAP / 2, yb - 45, lab, fs=32, color=col)
            c.text(x0 - GAP / 2, yb + 45, sub, fs=24, color=col)
            grid(c, x0, yb - M * BC / 2, Mx, BC, fcs=hl(M, M, (0,), (0,), OCHRE), fs=26, fmt=lambda v: f"${int(v)}$")
            c.text(x0 + M * BC / 2, TYT, title if title.startswith("$") else T(title), fs=30)
            under(c, x0 + M * BC / 2, yb + M * BC / 2, sym, rf"${M} \times {M}$")
    c.save("s4-multichannel-e2e-v4" if e2e else "s4-multichannel-xcorr-rgb-v4", OUT)


# ---------------------------------------------------------------- C: three in, two out
def in_out():
    BC = 96
    c = Canvas(2900, 1450)
    MID = 720
    LX = 140
    stack(c, LX, MID - N * CELL / 2 + 40, Xs, CELL, lambda k: hl(N, N, (0, 1), (0, 1), COL[k]))
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$",
          r"$C_{\mathrm{in}} = 3$")
    KX = 1050
    ys = [370, 1060]
    for o, (Wk, Hm, y) in enumerate(zip((W1, W2), (H1, H2), ys)):
        harrow(c, (LX + N * CELL + 2 * off + 50, MID + (y - MID) * 0.3), (KX - 160, y), lw=3)
        c.text(KX - 90, y, r"$\star$", fs=48)
        stack(c, KX, y - CELL + 40, Wk, CELL, lambda k: full(2, 2, COL[k], 0.4))
        under(c, KX + CELL, y + CELL + 40, rf"$W_{o + 1}$", r"$3 \times 2 \times 2$")
        c.text(KX + 2 * CELL + 2 * off + 110, y, r"$=$", fs=50)
        hx = KX + 2 * CELL + 2 * off + 220
        grid(c, hx, y - M * BC / 2, Hm, BC, fcs=hl(M, M, (0,), (0,), OCOL[o], 0.5), fs=26)
        under(c, hx + M * BC / 2, y + M * BC / 2, rf"$h_{o + 1}$", rf"${M} \times {M}$", col=OCOL[o])
        harrow(c, (hx + M * BC + 50, y), (hx + M * BC + 330, MID + (y - MID) * 0.3), lw=3)
    OX = hx + M * BC + 400
    stack(c, OX, MID - M * BC / 2 + 20, [H1, H2], BC, lambda k: hl(M, M, (0,), (0,), OCOL[k], 0.5), fs=26)
    under(c, OX + M * BC / 2, MID + M * BC / 2 + 20, r"$H$", rf"$2 \times {M} \times {M}$", r"$C_{\mathrm{out}} = 2$")
    TYT = 70
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(KX + CELL + off, TYT, T("kernels"), fs=30)
    c.text(hx + M * BC / 2, TYT, T("feature maps"), fs=30)
    c.text(OX + M * BC / 2 + off / 2, TYT, T("output channels"), fs=30)
    c.save("s4-channels-in-out-rgb-v3", OUT)


# ---------------------------------------------------------------- D: the next layer
def second_layer():
    BC = 96
    rng = np.random.default_rng(2)
    K = [[rng.integers(0, 2, size=(2, 2)), rng.integers(0, 2, size=(2, 2))] for _ in range(5)]
    outs = [xc(H1, a) + xc(H2, b_) for a, b_ in K]
    M2 = outs[0].shape[0]
    c = Canvas(3050, 1820)
    MID = 910
    LX = 140
    stack(c, LX, MID - M * BC / 2 + 20, [H1, H2], BC, lambda k: hl(M, M, (0, 1), (0, 1), OCOL[k], 0.5), fs=26)
    under(c, LX + M * BC / 2, MID + M * BC / 2 + 20, r"$H^{(1)}$", rf"$2 \times {M} \times {M}$",
          r"$C_{\mathrm{in}} = 2$")
    kc, OC = 62, 84
    KX = 1050
    ys = [230 + i * 330 for i in range(5)]
    for o, (Kk, y) in enumerate(zip(K, ys)):
        harrow(c, (LX + M * BC + off + 50, MID + (y - MID) * 0.22), (KX - 160, y), lw=2.6)
        c.text(KX - 90, y, r"$\star$", fs=44)
        for k in (1, 0):
            grid(c, KX + k * 32, y - kc + 16 - k * 32, Kk[k], kc, fcs=full(2, 2, OCOL[k], 0.5), fs=21, z=8 - 4 * k,
                 show=(k == 0))
        c.text(KX + 2 * kc + 32 + 90, y + 6, rf"$W^{{(2)}}_{o + 1}$", fs=30)
        ex = KX + 2 * kc + 32 + 220
        c.text(ex, y, r"$=$", fs=46)
        hx = ex + 90
        grid(c, hx, y - M2 * OC / 2, outs[o], OC, fcs=hl(M2, M2, (0,), (0,), OCOL2[o], 0.5), fs=21)
        c.text(hx + M2 * OC + 75, y, rf"$h^{{(2)}}_{o + 1}$", fs=30, color=OCOL2[o])
        harrow(c, (hx + M2 * OC + 160, y), (hx + M2 * OC + 430, MID + (y - MID) * 0.2), lw=2.6)
    OX = hx + M2 * OC + 510
    for o in (4, 3, 2, 1, 0):
        grid(c, OX + o * 34, MID - M2 * OC / 2 - o * 34 + 60, outs[o], OC, fcs=hl(M2, M2, (0,), (0,), OCOL2[o], 0.5),
             fs=21, z=20 - 3 * o, show=(o == 0))
    under(c, OX + M2 * OC / 2 + 20, MID + M2 * OC / 2 + 60, r"$H^{(2)}$", rf"$5 \times {M2} \times {M2}$",
          r"$C_{\mathrm{out}} = 5$")
    TYT = 70
    c.text(LX + M * BC / 2 + off / 2, TYT, T("previous output"), fs=30)
    c.text(KX + kc + 16, TYT, T("5 kernels"), fs=30)
    c.text(hx + M2 * OC / 2, TYT, T("feature maps"), fs=30)
    c.text(OX + M2 * OC / 2 + 68, TYT, T("output channels"), fs=30)
    c.save("s4-channels-second-layer-v2", OUT)


def second_layer_z():
    BC = 96
    rng = np.random.default_rng(2)
    K = [[rng.integers(0, 2, size=(2, 2)), rng.integers(0, 2, size=(2, 2))] for _ in range(5)]
    outs = [xc(H1, a) + xc(H2, b_) for a, b_ in K]
    M2 = outs[0].shape[0]
    c = Canvas(3050, 1820)
    MID = 910
    LX = 140
    stack(c, LX, MID - M * BC / 2 + 20, [H1, H2], BC, lambda k: hl(M, M, (0, 1), (0, 1), OCOL[k], 0.5), fs=26)
    under(c, LX + M * BC / 2, MID + M * BC / 2 + 20, r"$H^{(1)}$", rf"$2 \times {M} \times {M}$",
          r"$C_{\mathrm{in}} = 2$")
    kc, OC = 62, 84
    KX = 1050
    ys = [230 + i * 330 for i in range(5)]
    for o, (Kk, y) in enumerate(zip(K, ys)):
        harrow(c, (LX + M * BC + off + 50, MID + (y - MID) * 0.22), (KX - 160, y), lw=2.6)
        c.text(KX - 90, y, r"$\star$", fs=44)
        for k in (1, 0):
            grid(c, KX + k * 32, y - kc + 16 - k * 32, Kk[k], kc, fcs=full(2, 2, OCOL[k], 0.5), fs=21, z=8 - 4 * k,
                 show=(k == 0))
        c.text(KX + 2 * kc + 32 + 90, y + 6, rf"$W^{{(2)}}_{o + 1}$", fs=30)
        ex = KX + 2 * kc + 32 + 220
        c.text(ex, y, r"$=$", fs=46)
        hx = ex + 90
        grid(c, hx, y - M2 * OC / 2, outs[o], OC, fcs=hl(M2, M2, (0,), (0,), OCOL2[o], 0.5), fs=21)
        c.text(hx + M2 * OC + 75, y, rf"$z^{{(2)}}_{o + 1}$", fs=30, color=OCOL2[o])
        harrow(c, (hx + M2 * OC + 160, y), (hx + M2 * OC + 430, MID + (y - MID) * 0.2), lw=2.6)
    OX = hx + M2 * OC + 510
    for o in (4, 3, 2, 1, 0):
        grid(c, OX + o * 34, MID - M2 * OC / 2 - o * 34 + 60, outs[o], OC, fcs=hl(M2, M2, (0,), (0,), OCOL2[o], 0.5),
             fs=21, z=20 - 3 * o, show=(o == 0))
    under(c, OX + M2 * OC / 2 + 20, MID + M2 * OC / 2 + 60, r"$Z^{(2)}$", rf"$5 \times {M2} \times {M2}$",
          r"$C_{\mathrm{out}} = 5$")
    TYT = 34
    c.text(LX + M * BC / 2 + off / 2, TYT, T("previous output"), fs=30)
    c.text(LX + M * BC / 2 + off / 2, TYT + 56, r"$(\mathrm{activation},\ H^{(1)} = g(Z^{(1)}))$", fs=22, color=MUTED)
    c.text(KX + kc + 16, TYT, T("5 kernels"), fs=30)
    c.text(hx + M2 * OC / 2, TYT, T("feature maps"), fs=30)
    c.text(hx + M2 * OC / 2, TYT + 56, r"$(\mathrm{pre}$-$\mathrm{activation})$", fs=22, color=MUTED)
    c.text(OX + M2 * OC / 2 + 68, TYT, T("output channels"), fs=30)
    c.save("s4-channels-second-layer-v5", OUT)


# ---------------------------------------------------------------- E: three in, two out, labelled as pre-activations
def in_out_z(e2e):
    """Channels-part version: the maps are z_1, z_2, stacked as Z (no activation yet).
    e2e=True (for the bias-and-activation part): the same figure with two more steps per kernel,
    + b_o -> z_o and g -> h_o, and the output stack is H."""
    BC = 90
    c = Canvas(4350 if e2e else 2900, 1450)
    MID = 720
    LX = 140
    stack(c, LX, MID - N * CELL / 2 + 40, Xs, CELL, lambda k: hl(N, N, (0, 1), (0, 1), COL[k]))
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$",
          r"$C_{\mathrm{in}} = 3$")
    KX = 1050
    ys = [370, 1060]
    GAP = 260
    TYT = 70
    outs = []
    for o, (Wk, Hm, y) in enumerate(zip((W1, W2), (H1, H2), ys)):
        harrow(c, (LX + N * CELL + 2 * off + 50, MID + (y - MID) * 0.3), (KX - 160, y), lw=3)
        c.text(KX - 90, y, r"$\star$", fs=48)
        stack(c, KX, y - CELL + 40, Wk, CELL, lambda k: full(2, 2, COL[k], 0.4))
        under(c, KX + CELL, y + CELL + 40, rf"$W_{o + 1}$", r"$3 \times 2 \times 2$")
        c.text(KX + 2 * CELL + 2 * off + 110, y, r"$=$", fs=50)
        hx = KX + 2 * CELL + 2 * off + 220
        grid(c, hx, y - M * BC / 2, Hm, BC, fcs=hl(M, M, (0,), (0,), OCOL[o], 0.5), fs=26)
        if not e2e:
            under(c, hx + M * BC / 2, y + M * BC / 2, rf"$z_{o + 1}$", rf"${M} \times {M}$", col=OCOL[o])
            outs.append(Hm)
            last = hx
        else:
            under(c, hx + M * BC / 2, y + M * BC / 2, rf"$X \star W_{o + 1}$", rf"${M} \times {M}$")
            b = -int(np.sort(Hm.ravel())[3])
            Z = Hm + b
            Hh = np.maximum(Z, 0)
            x0 = hx
            for Mx, sym, lab, sub, col in ((Z, rf"$z_{o + 1}$", rf"$+\ b_{o + 1}$", rf"$b_{o + 1} = {b}$", BLUE),
                                           (Hh, rf"$h_{o + 1}$", r"$g$", r"$\mathrm{ReLU}$", ACT)):
                x1 = x0 + M * BC + GAP
                harrow(c, (x0 + M * BC + 45, y), (x1 - 45, y), lw=3)
                c.text(x1 - GAP / 2, y - 45, lab, fs=30, color=col)
                c.text(x1 - GAP / 2, y + 45, sub, fs=23, color=col)
                grid(c, x1, y - M * BC / 2, Mx, BC, fcs=hl(M, M, (0,), (0,), OCOL[o], 0.5), fs=26,
                     fmt=lambda v: f"${int(v)}$")
                under(c, x1 + M * BC / 2, y + M * BC / 2, sym, rf"${M} \times {M}$", col=OCOL[o])
                x0 = x1
            outs.append(Hh)
            last = x0
            if o == 0:
                c.text(hx + M * BC / 2, TYT, T("weighted sums"), fs=30)
                c.text(hx + M * BC + GAP + M * BC / 2, TYT, r"$\mathrm{pre}$-$\mathrm{activations}$", fs=30)
                c.text(last + M * BC / 2, TYT, T("activations"), fs=30)
        harrow(c, (last + M * BC + 50, y), (last + M * BC + 330, MID + (y - MID) * 0.3), lw=3)
    OX = last + M * BC + 400
    stack(c, OX, MID - M * BC / 2 + 20, outs, BC, lambda k: hl(M, M, (0,), (0,), OCOL[k], 0.5), fs=26)
    under(c, OX + M * BC / 2, MID + M * BC / 2 + 20, r"$H$" if e2e else r"$Z$", rf"$2 \times {M} \times {M}$",
          r"$C_{\mathrm{out}} = 2$")
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(KX + CELL + off, TYT, T("kernels"), fs=30)
    if not e2e:
        c.text(hx + M * BC / 2, TYT, T("feature maps"), fs=30)
        c.text(hx + M * BC / 2, TYT + 64, r"$(\mathrm{pre}$-$\mathrm{activation})$", fs=22, color=MUTED)
    c.text(OX + M * BC / 2 + off / 2, TYT, T("output channels"), fs=30)
    c.save("s4-channels-in-out-e2e-v2" if e2e else "s4-channels-in-out-rgb-v6", OUT)


one_kernel(False)
one_kernel(True)
in_out_z(False)
in_out_z(True)
second_layer_z()
