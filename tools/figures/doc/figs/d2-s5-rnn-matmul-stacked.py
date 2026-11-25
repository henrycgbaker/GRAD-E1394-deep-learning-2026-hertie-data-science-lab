"""d2-s5-rnn-matmul-stacked: the RNN step's matrix figures redrawn with the two products STACKED vertically
(as in d2-s5-unit-three's recurrent -mat and d2-s5-rnn-matmul-build): the x-path (x_t times W_xh, blue) on top,
the h-path (h_{t-1} times W_hh, terracotta) directly beneath, the weight matrices in one column, the inputs
right-aligned against the times sign; each product to the right of its row, then '+' between them, then the sum.
Same data, frames and colours as the side-by-side originals (kept, unchanged):
  -stage<N>-<k>   d2-s5-rnn-matmul-stages (bias folded into W_xh): N = 1 one obs x one unit, 2 one obs x a layer,
                  3 a batch x one unit, 4 a batch x a layer; k = 1..8 (placeholders; x-path; h-path; z = the sum;
                  tanh; h_t; W_hy read-out; dimensions). One GIF per stage.
  -batch-<k>      d2-s5-rnn-matmul-build's batch figure (X_t, H_{t-1}, b_h): k = 1 one row filled, 2 every row,
                  3 dimensions. One GIF.
Colours: data grey, W_xh blue, W_hh terracotta, W_hy ochre (each folded-in bias row in its weight's colour), tanh red.
C3 style (c3_style.py): every vector/matrix is a c3 block (square cells, inner grid, thin outer frame, light value
shading); data greyscale (the stage figures keep their tiny numbers: they are about the arithmetic), learned weights
in their colour; tanh is the red c3 activation arrow on the matrix side. The network diagrams on the left of the
stage figures are unchanged.
Folded-in bias (option B): the bias row (b_h as W_xh's last row, b_y as W_hy's last row) is drawn in its weight's
colour as its own c3 block, detached by a small gap (gap(S) = 12 at S = 44) below the rest of the matrix; the trailing
1 of the input row ([x_t, 1], [X_t, 1], [h_t, 1]) is a plain data cell detached by the same gap, so the two match."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Rectangle
from importlib.machinery import SourceFileLoader
from d2_common import OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint
from d2_s6_common import snap, write_gif
from c3_style import block as c3block, activation, tint as c3tint
from c3_2b import GLOW_PRODUCTS, SUF, LIFT, pglow, ncol

HERE = os.path.dirname(os.path.abspath(__file__))
B = SourceFileLoader("rmb", os.path.join(HERE, "d2-s5-rnn-matmul-build.py")).load_module()
ST = SourceFileLoader("rms", os.path.join(HERE, "d2-s5-rnn-matmul-stages.py")).load_module()
Fig, grey, wshade, DARK, LIGHTOP = B.Fig, B.grey, B.wshade, B.DARK, B.LIGHTOP
NAME = "d2-s5-rnn-matmul-stacked" + SUF


def vbrace(c, y0, y1, x, color=DARK, lw=3.2):
    """A '}' from y0 to y1 at x, pointing right."""
    ys = np.linspace(y0 + 4, y1 - 4, 200)
    t = (ys - y0) / (y1 - y0)
    xx = x + 24 * (np.minimum(t, 1 - t) * 2) ** 0.2
    c.ax.plot(xx, ys, color=color, lw=lw, zorder=5)


# ------------------------------------------------------------------ the four stages
DATA_EC = "#8a8a8a"
BY = np.random.default_rng(21).normal(0, .2, 4)   # b_y (V = 4 shown outputs)
SEP = "#d9d9d9"


def vec(f, x0, y0, vals, show, nums, dec=1):
    """A data block (input, state, product, sum, output): WHITE cells; tiny numbers when nums; dashed before."""
    S = f.S
    vals = np.atleast_2d(vals)
    c3block(f.c, x0, y0, vals, show=show, S=S)
    if show and nums:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                t = "1" if abs(v - 1) < 1e-9 else f"{v:.{dec}f}".replace("-", "−")
                f.c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, t, fs=8.5, color=INK, z=6)


def gap(S):
    """The detaching gap for a folded-in bias row and the trailing 1: 12 canvas units at S = 44."""
    return round(12 * S / 44)


def wmat(f, x0, y0, W, col, show=True, bias=False, S=None):
    """A learned weight as a c3 block in its colour; bias=True: its last row (the folded-in bias) also in the
    weight's colour, but as its own block, detached by gap(S) below the rest (option B). Height: rows*S (+ gap)."""
    S = S or f.S
    if not bias:
        c3block(f.c, x0, y0, W, weight=col, show=show, S=S)
        return
    n = W.shape[0] - 1
    c3block(f.c, x0, y0, W[:-1], weight=col, show=show, S=S)
    c3block(f.c, x0, y0 + n * S + gap(S), W[-1:], weight=col, show=show, S=S)


def vec1(f, x0, y0, vals, show, nums):
    """A data row/block whose last column is the trailing 1: that column detached by gap(S) (option B).
    x0 is the left edge; total width cols*S + gap(S)."""
    vals = np.atleast_2d(vals)
    vec(f, x0, y0, vals[:, :-1], show, nums)
    vec(f, x0 + (vals.shape[1] - 1) * f.S + gap(f.S), y0, vals[:, -1:], show, nums)


def act(c, x0, x1, y, lit, label=r"$\tanh$", fs=24):
    """The c3 activation (red arrow, name above in red); before its click the same arrow in pale grey."""
    if lit:
        activation(c, x0, x1, y, label, fs=fs)
    else:
        c.ax.annotate("", xy=(x1, y), xytext=(x0, y),
                      arrowprops=dict(arrowstyle="-|>", color=LIGHTOP, lw=3.6, mutation_scale=28), zorder=4)
        c.text((x0 + x1) / 2, y - 34, label, fs=fs, color=LIGHTOP)


STAGE_FRAMES = 10                               # stage 2: + 11 inner dims ringed, 12 outer dims ringed


def stage(R, U, k, nums=True, conform=False):
    """Frames: 1 placeholders; 2 x-path ([x_t, 1] W_xh); 3 the bias row of W_xh (and its trailing 1), NB box;
    4 h-path (h_{t-1} W_hh); 5 the sum z_t; 6 tanh; 7 h_t; 8 the next layer: h_t x W_hy; 9 = o_t; 10 dimensions.
    Data blocks stay white (tiny numbers when nums); weights keep their colours."""
    S = ST.S
    D, DX, DH, V = ST.D, ST.DX, ST.DH, ST.V
    X, H = ST.XB[:R], ST.HB[:R]
    WXH, WHH = ST.WXH[:, :U], ST.WHH[:, :U]
    WHY = np.vstack([ST.WHY[:U], BY[None]])        # last row = b_y, folded in like b_h
    P1, P2 = X @ WXH, H @ WHH
    Z = P1 + P2
    HT = np.tanh(Z)
    O = np.hstack([HT, np.ones((R, 1))]) @ WHY
    on = lambda kk: k >= kk                                                    # noqa: E731
    n = "1" if R == 1 else "n"
    NG = 62                                     # name gap above a block (as in the side-by-side original)
    G = gap(S)                                  # the detached bias row / trailing 1
    yw1 = 150                                   # top of W_xh
    yw2 = yw1 + DX * S + G + 90                 # top of W_hh
    y1, y2 = yw1 + (DX * S + G) / 2, yw2 + DH * S / 2
    ym = (y1 + y2) / 2
    # ---------------- x positions
    XN, XU, XO = 200, 520, 820                  # diagram: inputs, hidden units, outputs
    XSEP_D = XU                                 # layer split runs through h_t (it is both)
    XW = 1640                                   # left edge of the weight column
    xr = XW - 100                               # right edge of the inputs
    XP = XW + U * S + 300                       # products
    xb = XP + U * S / 2 + max(U * S / 2, 120) + 24
    XZ = xb + 130
    xa = XZ + U * S + 40
    XH = xa + 190
    XSEP = XH + U * S / 2                       # the layer split runs through h_t (it is both)
    XWY = XH + (U + 1) * S + G + 100
    XO2 = XWY + V * S + 150
    CW, CH = XO2 + V * S + 110, yw2 + DH * S + 330
    f = Fig(CW, CH, S)
    c = f.c
    # ---------------- network diagram (left): layer 1 | layer 2
    ys_x = [ym - 250 + (i + .5) * 30 for i in range(DX)]
    yh0 = ym + 110
    ys_h = [yh0 + (i + .5) * 26 for i in range(DH)]
    ys_u = [ym + (j - (U - 1) / 2) * 120 for j in range(U)]
    ys_o = [ym + (j - (V - 1) / 2) * 90 for j in range(V)]
    yd0, yd1 = ym - 330, ym + 330                # layer splits: pale, dotted, not full height
    c.ax.plot([XSEP_D, XSEP_D], [yd0, yd1], color="#c4c4c4", lw=1.8, ls=(0, (2, 3)), zorder=0)
    XDM = (XO + 22 + xr - DX * S) / 2            # diagram | matrices: darker, solid, full height
    c.ax.plot([XDM, XDM], [0, CH], color="#9a9a9a", lw=2.2, zorder=0)
    for j in range(U):
        for i, y in enumerate(ys_x):
            bias = i == DX - 1
            col = (OCHRE if (bias and on(3) and not on(4)) else BLUE) if on(2) else "#e3e3e3"
            c.ax.plot([XN, XU], [y, ys_u[j]], color=col, lw=1.1 if not (bias and on(3) and not on(4)) else 2.2,
                      alpha=.5 if on(2) else 1, zorder=1)
        for y in ys_h:
            c.ax.plot([XN, XU], [y, ys_u[j]], color=TERRA if on(4) else "#e3e3e3", lw=1.1,
                      alpha=.55 if on(4) else 1, zorder=1)
        for y in ys_o:
            c.ax.plot([XU, XO], [ys_u[j], y], color=OCHRE if on(8) else "#e3e3e3", lw=1.1,
                      alpha=.6 if on(8) else 1, zorder=1)
    for i, y in enumerate(ys_x):
        c.ax.add_patch(Circle((XN, y), 14, fc="white", ec=INK, lw=1.8, zorder=3))
    c.text(XN, ys_x[-1], r"$1$", fs=14, color=INK)
    for y in ys_h:
        c.ax.add_patch(Circle((XN, y), 14, fc="white", ec=INK, lw=1.8, zorder=3))
    for y in ys_u:
        if on(6):
            c.node((XU, y), r=34, icon="tanh", lw=3.2, icon_color=ACT)
        else:
            c.node((XU, y), r=34, lw=3.2, label=r"$\Sigma$" if on(5) else None, fs=22)
    y1o = ys_u[-1] + 110                          # the output layer's bias input: a 1
    for y in ys_o:
        c.ax.plot([XU, XO], [y1o, y], color=OCHRE if on(8) else "#e3e3e3", lw=1.1, alpha=.6 if on(8) else 1,
                  zorder=1)
    c.ax.add_patch(Circle((XU, y1o), 14, fc="white", ec=INK, lw=1.8, zorder=3))
    c.text(XU, y1o, r"$1$", fs=14, color=INK)
    for y in ys_o:
        c.ax.add_patch(Circle((XO, y), 22, fc="white", ec=INK if on(8) else "#c9c9c9", lw=2.4, zorder=3))
    c.text(XN - 40, ym - 250 + DX * 15, r"$\mathbf{x}_t$", fs=28, ha="right")
    c.text(XN - 40, yh0 + 3 * 26, r"$\mathbf{h}_{t-1}$", fs=28, ha="right")
    c.text(XU, ys_u[0] - 78, r"$\mathbf{h}_t$" if U > 1 else r"$h_{t,1}$", fs=28)
    c.text(XO, ys_o[0] - 62, r"$\mathbf{o}_t$", fs=28, color=INK if on(8) else LIGHTOP)

    def name(x0, cols, top, txt, col=INK, lit=True, gap=NG, fs=28):
        c.text(x0 + cols * S / 2, top - gap, txt, fs=fs, color=col if lit else LIGHTOP)

    DC = {}                                     # dimension label positions, for the conformability rings

    def dim(x0, cols, bottom, a, b_, key=None):
        if key:
            DC[key] = (x0 + cols * S / 2, bottom + 34, a, b_)
        if on(10) and key and conform:
            return
        if on(10):
            c.text(x0 + cols * S / 2, bottom + 34, rf"${a} \times {b_}$", fs=22, color=MUTED)

    def block(x0, yc, vals, show, dec=1):
        vec(f, x0, yc - vals.shape[0] * S / 2, vals, show, nums, dec)
        return yc - vals.shape[0] * S / 2, yc + vals.shape[0] * S / 2

    # ---------------- layer 1: x-path ([x_t, 1]: the trailing 1 detached by G, right edge at xr)
    xx = xr - DX * S - G
    t, bt = y1 - R * S / 2, y1 + R * S / 2
    vec1(f, xx, t, X, on(2), nums)
    name(xx + G / 2, DX, t, r"$[\mathbf{x}_t,\ 1]$" if R == 1 else r"$[\mathbf{X}_t,\ \mathbf{1}]$")
    dim(xx + G / 2, DX, bt, n, DX, key='x')
    c.text(xr + 50, y1, r"$\times$", fs=32, color=DARK if on(2) else LIGHTOP)
    wmat(f, XW, yw1, WXH, BLUE, show=on(2), bias=True)
    c.text(XW + U * S + 22, yw1 + 24, r"$\mathbf{W}_{xh}$", fs=28, color=BLUE, ha="left")
    if on(10):
        if conform:
            DC['wxh'] = (XW + U * S + 135, yw1 + 92, DX, U)
        else:
            c.text(XW + U * S + 22, yw1 + 74, rf"${DX} \times {U}$", fs=22, color=MUTED, ha="left")
    if on(3):                                                    # the bias: the trailing 1 and W_xh's last row
        bc = OCHRE if not on(4) else "#b9b9b9"
        lw = 4.5 if not on(4) else 2.2
        o = 0 if not on(4) else 4               # later clicks: the pale marker sits just outside the blocks'
        for bx, by, bw, bh in ((xr - S, t, S, R * S), (XW, yw1 + D * S + G, U * S, S)):   # own frames stay visible
            c.ax.add_patch(Rectangle((bx - o, by - o), bw + 2 * o, bh + 2 * o, fc="none", ec=bc, lw=lw, zorder=5))
        c.text(XW + U * S + 22, yw1 + D * S + G + S / 2, r"$\mathbf{b}_h$", fs=24, color=OCHRE if not on(4) else BLUE,
               ha="left")
        yb = CH - 190
        XNB = XDM + 60
        c.ax.add_patch(Rectangle((XNB, yb), 1250, 150, fc="#f6f6f6", ec="#b0b0b0", lw=2, zorder=2))
        c.text(XNB + 30, yb + 35, r"$\mathbf{NB}$", fs=26, color=DARK, ha="left")
        c.text(XNB + 30, yb + 85, r"bias folded in: $\mathbf{x}_t$ ends in a $1$, the last row of $\mathbf{W}_{xh}$ is $\mathbf{b}_h$", fs=22, color=DARK,
               ha="left")
        c.text(XNB + 30, yb + 125, r"(likewise $[\mathbf{h}_t, 1]$ and $\mathbf{b}_y$ in $\mathbf{W}_{hy}$); added before $\tanh$", fs=22,
               color=DARK, ha="left")
    # ---------------- layer 1: h-path
    t, bt = block(xr - DH * S, y2, H, on(4))
    name(xr - DH * S, DH, t, r"$\mathbf{h}_{t-1}$" if R == 1 else r"$\mathbf{H}_{t-1}$")
    dim(xr - DH * S, DH, bt, n, DH, key='h')
    c.text(xr + 50, y2, r"$\times$", fs=32, color=DARK if on(4) else LIGHTOP)
    wmat(f, XW, yw2, WHH, TERRA, show=on(4))
    c.text(XW + U * S + 22, yw2 + DH * S - 24, r"$\mathbf{W}_{hh}$", fs=28, color=TERRA, ha="left")
    if on(10):
        if conform:
            DC['whh'] = (XW + U * S + 135, yw2 + DH * S - 84, DH, U)
        else:
            c.text(XW + U * S + 22, yw2 + DH * S - 74, rf"${DH} \times {U}$", fs=22, color=MUTED, ha="left")
    # ---------------- products, '+', brace, z, tanh, h_t
    c.text(XP - 60, y1, r"$=$", fs=32, color=DARK if on(2) else LIGHTOP)
    if on(2): pglow(c, XP, y1 - R * S / 2, U * S, R * S, BLUE)      # 2b: a product of W_xh
    t, _ = block(XP, y1, P1, on(2),1)
    name(XP, U, t, r"$[\mathbf{x}_t,1]\,\mathbf{W}_{xh}$" if R == 1 else r"$[\mathbf{X}_t,\mathbf{1}]\,\mathbf{W}_{xh}$",
         col=ncol(BLUE, DARK), lit=on(2), gap=46 + LIFT, fs=22)
    c.text(XP - 60, y2, r"$=$", fs=32, color=DARK if on(4) else LIGHTOP)
    if on(4): pglow(c, XP, y2 - R * S / 2, U * S, R * S, TERRA)     # 2b: a product of W_hh
    t, _ = block(XP, y2, P2, on(4),1)
    name(XP, U, t, r"$\mathbf{h}_{t-1}\mathbf{W}_{hh}$" if R == 1 else r"$\mathbf{H}_{t-1}\mathbf{W}_{hh}$",
         col=ncol(TERRA, DARK), lit=on(4), gap=46 + LIFT, fs=22)
    c.text(XP + U * S / 2, ym + 10, r"$+$", fs=44, color=DARK if on(4) else LIGHTOP)
    vbrace(c, y1 - R * S / 2 - 10, y2 + R * S / 2 + 10, xb, color=DARK if on(5) else LIGHTOP)
    c.text(XZ - 50, ym, r"$=$", fs=32, color=DARK if on(5) else LIGHTOP)
    t, bt = block(XZ, ym, Z, on(5),1)
    name(XZ, U, t, r"$\mathbf{z}_t$" if R == 1 else r"$\mathbf{Z}_t$")
    if on(5) and U > 1:
        c.text(XZ + U * S / 2, bt + (32 if not on(10) else 80), r"$\mathrm{pre\text{-}activation}$", fs=20,
               color=MUTED)
    dim(XZ, U, bt, n, U, key='z')
    act(c, xa, xa + 150, ym, on(6))
    t, bt = block(XH, ym, HT, on(7),1)
    name(XH, U, t, r"$\mathbf{h}_t$" if R == 1 else r"$\mathbf{H}_t$")
    dim(XH, U, bt, n, U)
    # ---------------- layer 2: h_t x W_hy = o_t, on the same row
    c.ax.plot([XSEP, XSEP], [yd0, yd1], color="#c4c4c4", lw=1.8, ls=(0, (2, 3)), zorder=0)
    c.text(XWY - 50, ym, r"$\times$", fs=32, color=DARK if on(8) else LIGHTOP)
    vec(f, XH + U * S + G, ym - R * S / 2, np.ones((R, 1)), on(8), nums)  # h_t's trailing 1 (layer 2), detached
    hy = (U + 1) * S + G                        # W_hy's height with its detached b_y row
    wmat(f, XWY, ym - hy / 2, WHY, OCHRE, show=on(8), bias=True)
    if on(8):
        c.text(XWY + V * S + 14, ym + hy / 2 - S / 2, r"$\mathbf{b}_y$", fs=22, color=OCHRE, ha="left")
    name(XWY, V, ym - hy / 2, r"$\mathbf{W}_{hy}$", col=OCHRE, lit=on(8), gap=42)
    dim(XWY, V, ym + hy / 2, U + 1, "V")
    c.text(XO2 - 50, ym, r"$=$", fs=34, color=DARK if on(9) else LIGHTOP)
    if on(9): pglow(c, XO2, ym - R * S / 2, V * S, R * S, OCHRE)    # 2b: o_t = [h_t, 1] W_hy, a product of W_hy
    t, bt = block(XO2, ym, O, on(9),1)
    name(XO2, V, t, r"$\mathbf{o}_t$" if R == 1 else r"$\mathbf{O}_t$", col=ncol(OCHRE, INK), lit=on(9), gap=NG + LIFT)
    dim(XO2, V, bt, n, "V")
    if conform and on(10):                      # dims drawn with f.dims so a and b can be ringed
        P = {kk: f.dims(cx, cy, a, b_, fs=22) for kk, (cx, cy, a, b_) in DC.items()}
        if on(11) and not on(12):               # inner dimensions must match
            for u, w in (("x", "wxh"), ("h", "whh")):
                ca, cw = P[u][1], P[w][0]
                f.ring(*ca, P[u][3] + 14, 40)
                f.ring(*cw, P[w][2] + 14, 40)
                f.dotted(ca, cw)
        if on(12):                              # the outer dimensions give the result
            for u, w in (("x", "wxh"), ("h", "whh")):
                f.ring(*P[u][0], P[u][2] + 14, 40)
                f.ring(*P[w][1], P[w][3] + 14, 40)
            f.ring(*P["z"][0], P["z"][2] + 14, 40)
            f.ring(*P["z"][1], P["z"][3] + 14, 40)
    return c


# ------------------------------------------------------------------ one weight matrix (concat)
def concat(joined, nums=False):
    """[x_t, 1] and h_{t-1} side by side times W_xh (bias row folded in, as in the stages) stacked on W_hh:
    frame 1 apart and coloured; frame 2 joined into one 1 x (d+1+d_h) row and one (d+1+d_h) x d_h matrix,
    colourless, braces marking which part was which. Same data and style as the stages (stage 2).
    C3: blank cells (decision 3a); joined, the row and W are each ONE block (one frame)."""
    S2 = 46
    D, DX, DH = ST.D, ST.DX, ST.DH
    X, H = ST.XB[0], ST.HB[0]
    WXH, WHH = ST.WXH, ST.WHH
    Z = X @ WXH + H @ WHH
    HT = np.tanh(Z)
    f = Fig(2650, 1270, S2)
    c = f.c
    NG = 62
    y0 = 200
    xr = 150
    gap = 0 if joined else 26
    G = 0 if joined else globals()["gap"](S2)   # apart: the trailing 1 and the b_h row detached (option B)
    yr = y0 + (DX + DH) * S2 / 2 - S2 / 2 + (gap + G) / 2
    if joined:
        vec(f, xr, yr, np.r_[X, H][None], True, nums)
    else:
        vec1(f, xr, yr, X[None], True, nums)
        vec(f, xr + DX * S2 + G + gap, yr, H[None], True, nums)
    wr = xr + (DX + DH) * S2 + gap + G
    if not joined:
        c.text(xr + (DX * S2 + G) / 2, yr - NG, r"$[\mathbf{x}_t,\ 1]$", fs=28)
        c.text(xr + DX * S2 + G + gap + DH * S2 / 2, yr - NG, r"$\mathbf{h}_{t-1}$", fs=28)
    else:
        B.brace(c, xr, xr + DX * S2, yr - 22, BLUE, r"$[\mathbf{x}_t,\ 1]$", up=True)
        B.brace(c, xr + DX * S2, wr, yr - 22, TERRA, r"$\mathbf{h}_{t-1}$", up=True)
    c.text((xr + wr) / 2, yr + S2 + 46, r"$[\mathbf{x}_t,\ 1,\ \mathbf{h}_{t-1}]$", fs=26, color=DARK)
    c.text((xr + wr) / 2, yr + S2 + 96, rf"$1 \times {DX + DH}$", fs=22, color=MUTED)
    xw = wr + 130
    c.text(xw - 65, yr + S2 / 2, r"$\times$", fs=34, color=DARK)
    if joined:
        wmat(f, xw, y0, np.zeros((DX + DH, DH)), MUTED)
        B.brace_v(c, y0, y0 + DX * S2, xw + DH * S2 + 18, BLUE, r"$\mathbf{W}_{xh}$")
        B.brace_v(c, y0 + DX * S2, y0 + (DX + DH) * S2, xw + DH * S2 + 18, TERRA, r"$\mathbf{W}_{hh}$")
    else:
        wmat(f, xw, y0, WXH, BLUE, bias=True)
        wmat(f, xw, y0 + DX * S2 + G + gap, WHH, TERRA)
        c.text(xw + DH * S2 + 22, y0 + DX * S2 / 2, r"$\mathbf{W}_{xh}$", fs=28, color=BLUE, ha="left")
        c.text(xw + DH * S2 + 22, y0 + D * S2 + G + S2 / 2, r"$\mathbf{b}_h$", fs=24, color=BLUE, ha="left")
        c.text(xw + DH * S2 + 22, y0 + DX * S2 + G + gap + DH * S2 / 2, r"$\mathbf{W}_{hh}$", fs=28, color=TERRA,
               ha="left")
    c.text(xw + DH * S2 / 2, y0 - NG + 10, r"$\mathbf{W}$", fs=28)
    c.text(xw + DH * S2 / 2, y0 + (DX + DH) * S2 + gap + G + 46, rf"${DX + DH} \times {DH}$", fs=22, color=MUTED)
    xz = xw + DH * S2 + 330
    c.text(xz - 70, yr + S2 / 2, r"$=$", fs=34, color=DARK)
    vec(f, xz, yr, Z[None], True, nums)
    c.text(xz + DH * S2 / 2, yr - NG, r"$\mathbf{z}_t$", fs=28)
    c.text(xz + DH * S2 / 2, yr + S2 + 46, rf"$1 \times {DH}$", fs=22, color=MUTED)
    xh = xz + DH * S2 + 260
    act(c, xz + DH * S2 + 40, xh - 40, yr + S2 / 2, True)
    vec(f, xh, yr, HT[None], True, nums)
    c.text(xh + DH * S2 / 2, yr - NG, r"$\mathbf{h}_t$", fs=28)
    c.text(xh + DH * S2 / 2, yr + S2 + 46, rf"$1 \times {DH}$", fs=22, color=MUTED)
    return c


# ------------------------------------------------------------------ the batch figure
def batch(k):
    s = 44
    D, DH, N, I = B.D, B.DH, B.N, 2
    rng2 = np.random.default_rng(3)
    Xb = np.vstack([rng2.uniform(-1, 1, D) for _ in range(N)]); Xb[I] = B.X
    Hb = np.vstack([np.tanh(rng2.normal(0, .5, DH)) for _ in range(N)]); Hb[I] = B.HP
    P1, P2 = Xb @ B.WXH, Hb @ B.WHH
    Ht = np.tanh(P1 + P2 + B.BH)
    f = Fig(3000, 1230, s)
    c = f.c
    rowshow = lambda i: k >= 2 or i == I                                       # noqa: E731
    yw1 = 110
    yw2 = yw1 + D * s + 120
    y1, y2 = yw1 + D * s / 2, yw2 + DH * s / 2

    def g(x0, yc, vals, fc=None):
        top = yc - vals.shape[0] * s / 2
        if k >= 2:
            c3block(c, x0, top, vals, S=s)
        else:                                   # only row I computed: the rest are placeholders
            c3block(c, x0, top, vals, show=False, S=s)
            c3block(c, x0, top + I * s, vals[I][None], S=s, scale=np.abs(vals).max())
        f.box(x0, top + I * s, 1, vals.shape[1], DARK, 3.5)

    def lab(x0, cols, yc, rows, name, sub, shape, below=None):
        top = yc - rows * s / 2
        c.text(x0 + cols * s / 2, top - 78, name, fs=28)
        if sub:
            c.text(x0 + cols * s / 2, top - 32, sub, fs=24, color=DARK)
        if k >= 3:
            c.text(x0 + cols * s / 2, (below or yc + rows * s / 2 + 36), shape, fs=24, color=MUTED)

    XW = 980
    xr = XW - 100
    # x-path
    g(xr - D * s, y1, Xb, lambda i, j, v: grey(v))
    lab(xr - D * s, D, y1, N, r"$\mathbf{X}_t$", r"$\mathbf{x}_{i,t}$", rf"$n \times {D}$")
    c.text(xr + 50, y1, r"$\times$", fs=32, color=DARK)
    wmat(f, XW, yw1, B.WXH, BLUE, S=s)
    c.text(XW + DH * s + 22, yw1 + 24, r"$\mathbf{W}_{xh}$", fs=28, color=BLUE, ha="left")
    if k >= 3:
        c.text(XW + DH * s + 22, yw1 + 74, rf"${D} \times {DH}$", fs=24, color=MUTED, ha="left")
    # h-path
    g(xr - DH * s, y2, Hb, lambda i, j, v: grey(v, .78))
    lab(xr - DH * s, DH, y2, N, r"$\mathbf{H}_{t-1}$", r"$\mathbf{h}_{i,t-1}$", rf"$n \times {DH}$")
    c.text(xr + 50, y2, r"$\times$", fs=32, color=DARK)
    wmat(f, XW, yw2, B.WHH, TERRA, S=s)
    c.text(XW + DH * s + 22, yw2 + DH * s - 24, r"$\mathbf{W}_{hh}$", fs=28, color=TERRA, ha="left")
    if k >= 3:
        c.text(XW + DH * s + 22, yw2 + DH * s - 74, rf"${DH} \times {DH}$", fs=24, color=MUTED, ha="left")
    # products, '+', bias
    XP = XW + DH * s + 230
    c.text(XP - 60, y1, r"$=$", fs=32, color=DARK)
    if k >= 2: pglow(c, XP, y1 - N * s / 2, DH * s, N * s, BLUE)
    g(XP, y1, P1, lambda i, j, v: grey(v))
    c.text(XP + DH * s / 2, y1 - N * s / 2 - 30 - (LIFT if k >= 2 else 0), r"$\mathbf{X}_t\mathbf{W}_{xh}$", fs=22, color=ncol(BLUE) if k >= 2 else DARK)
    c.text(XP - 60, y2, r"$=$", fs=32, color=DARK)
    if k >= 2: pglow(c, XP, y2 - N * s / 2, DH * s, N * s, TERRA)
    g(XP, y2, P2, lambda i, j, v: grey(v))
    c.text(XP + DH * s / 2, y2 - N * s / 2 - 30 - (LIFT if k >= 2 else 0), r"$\mathbf{H}_{t-1}\mathbf{W}_{hh}$", fs=22, color=ncol(TERRA) if k >= 2 else DARK)
    c.text(XP + DH * s / 2, (y1 + N * s / 2 + y2 - N * s / 2) / 2 + 10, r"$+$", fs=44, color=DARK)
    yb = y2 + N * s / 2 + 90
    c.text(XP + DH * s / 2, yb - 50, r"$+$", fs=44, color=DARK)
    wmat(f, XP, yb, B.BH[None], MUTED, S=s)
    c.text(XP + DH * s + 18, yb + s / 2, r"$\mathbf{b}_h$", fs=26, ha="left")
    if k >= 3:
        c.text(XP + DH * s / 2, yb + s + 34, rf"$1 \times {DH}$", fs=24, color=MUTED)
    # the sum: brace over all three, tanh, H_t
    xb = XP + DH * s + 90
    ytop, ybot = y1 - N * s / 2 - 10, yb + s + 10
    vbrace(c, ytop, ybot, xb)
    ym = (ytop + ybot) / 2
    xa = xb + 60
    act(c, xa, xa + 190, ym, True)
    XH = xa + 230
    g(XH, ym, Ht, lambda i, j, v: grey(v, 0.66, 0.5))
    lab(XH, DH, ym, N, r"$\mathbf{H}_t$", r"$\mathbf{h}_{i,t}$", rf"$n \times {DH}$")
    return c


if __name__ == "__main__":
    for nn, (R, U) in enumerate([(1, 1), (1, ST.DH), (ST.NB, 1), (ST.NB, ST.DH)], 1):
        for tag, nums in ((("num", True),) if GLOW_PRODUCTS else (("num", True), ("blank", False))):
            cf = nn == 2                        # stage 2 also carries the conformability clicks (11, 12)
            nf = STAGE_FRAMES + (2 if cf else 0)
            ims = [snap(stage(R, U, k, nums, cf), f"{NAME}-stage{nn}-{tag}-{k}") for k in range(1, nf + 1)]
            write_gif(ims, [1400] * (nf - 1) + [3000], f"{NAME}-stage{nn}-{tag}.gif")
    ims = [snap(concat(j), f"{NAME}-concat-{k}") for k, j in ((1, False), (2, True))]
    write_gif(ims, [2200, 3000], f"{NAME}-concat.gif")
    ims = [snap(batch(k), f"{NAME}-batch-{k}") for k in (1, 2, 3)]
    write_gif(ims, [1600, 1600, 3000], f"{NAME}-batch.gif")
