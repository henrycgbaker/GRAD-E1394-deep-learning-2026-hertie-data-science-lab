"""d2-s5-rnn-matmul-build: one RNN step as matrix products, built click by click in the style of Day 1 S2's
matrix-multiplication section (s1-matmul-v4): network diagram on the left, matrix products on the right,
white placeholder cells that fill in, the non-linearity in red, dimensions on the last clicks.
    h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h),   d = 10, d_h = 6, row vectors (tokens are rows).
Cells are shaded by value (no printed numbers), so h_{t-1} and h_t visibly differ.
Frames (one per click):
  -1  all cells empty (placeholders), names only
  -2  x_t filled (the new token's embedding)
  -3  x_t W_xh: W_xh filled, its product row filled; blue edges in the diagram
  -4  h_{t-1} W_hh: the old state and W_hh filled, the second product row; terra edges
  -5  + b_h: the bias row; the two big plus signs lit (the sum happens BEFORE the activation)
  -6  = z_t, the pre-activation
  -7  tanh -> h_t, the activation (darker)
  -8  dimensions under / beside every block
  -9  conformable: the inner dimensions ringed in red and joined by dotted red lines
  -10 the outer dimensions ringed: (1 x 10)(10 x 6) -> 1 x 6
Also:
  -concat-1/-2  [x_t, h_{t-1}] (1 x 16) times W (16 x 6): coloured blocks, then fully joined and colourless with
               coloured braces showing which part was which
  -batch-1..3   the same step for a batch: one row filled, all rows filled, dimensions
  -out-1..4     reading a prediction: h_t W_hy + b_y = o_t (logits), softmax -> y-hat_t, dimensions
Colours: data grey, W_xh blue, W_hh terracotta, W_hy ochre, bias neutral grey, tanh/softmax red, rings salmon."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint
from d2_s6_common import snap, write_gif

NAME = "d2-s5-rnn-matmul-build"
D, DH, N, V = 10, 6, 5, 8
rng = np.random.default_rng(7)
X = rng.uniform(-1, 1, D)
HP = np.tanh(rng.normal(0, 0.5, DH))
WXH = rng.normal(0, 0.45, (D, DH))
WHH = rng.normal(0, 0.45, (DH, DH))
BH = rng.normal(0, 0.2, DH)
P1, P2 = X @ WXH, HP @ WHH
Z = P1 + P2 + BH
HT = np.tanh(Z)
RING = "#ef7f7a"
DARK = "#555555"
LIGHTOP = "#c8c8c8"


def grey(v, base=0.86, k=0.55):
    g = max(0.25, base - k * min(1.0, abs(v)))
    return (g, g, g)


def wshade(col, j, n):
    return tint(col, 0.22 + 0.5 * j / max(1, n - 1))


class Fig:
    def __init__(self, W, H, S):
        self.c = Canvas(W, H)
        self.S = S

    def grid(self, x0, y0, vals, fc, show=True, lw=1.4):
        """vals 2-D; fc(i, j, v) -> colour. show False: dashed white placeholders."""
        S = self.S
        vals = np.atleast_2d(vals)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if show:
                    self.c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc(i, j, vals[i, j]),
                                                  ec="#8a8a8a", lw=lw, zorder=2))
                else:
                    self.c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="white", ec="#c9c9c9",
                                                  lw=1.2, ls=(0, (3, 3)), zorder=2))

    def box(self, x0, y0, rows, cols, color=INK, lw=4.5, z=5):
        S = self.S
        self.c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * S, fc="none", ec=color, lw=lw, zorder=z))

    def ring(self, x, y, w, h):
        self.c.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=14",
                                           fc="none", ec=RING, lw=4, zorder=8))

    def dotted(self, p, q):
        self.c.ax.plot([p[0], q[0]], [p[1], q[1]], color=RING, lw=3, ls=(0, (2, 2.5)), zorder=8)

    def dims(self, cx, cy, a, b, fs=24, color=MUTED, gap=62):
        """'a x b' centred at (cx, cy); returns the centres of a and b (for rings)."""
        self.c.text(cx, cy, r"$\times$", fs=fs, color=color)
        pa, pb = (cx - gap, cy), (cx + gap, cy)
        self.c.text(*pa, rf"${a}$", fs=fs, color=color, ha="right" if len(str(a)) > 1 else "center")
        self.c.text(*pb, rf"${b}$", fs=fs, color=color, ha="left" if len(str(b)) > 1 else "center")
        wa = 26 * len(str(a)) * fs / 24
        wb = 26 * len(str(b)) * fs / 24
        ca = (cx - gap - (wa / 2 if len(str(a)) > 1 else 0), cy)
        cb = (cx + gap + (wb / 2 if len(str(b)) > 1 else 0), cy)
        return ca, cb, max(wa, 30), max(wb, 30)


# ------------------------------------------------------------------ the main build
S = 58
YW = 170                                   # top of W_xh
YHH = YW + D * S + 34                      # top of W_hh
XW = 1560                                  # left edge of the W stack
XX = XW - 110 - D * S                      # x_t row
XHP = XW - 110 - DH * S                    # h_{t-1} row, right-aligned with x_t
YX = YW + (D / 2 - 0.5) * S                # x_t sits on the middle of W_xh
YH = YHH + (DH / 2 - 0.5) * S
XP = XW + DH * S + 300                     # the addition column
YPLUS1 = (YX + S + YH) / 2
YB = YH + S + 150
YEQ = YB + S + 62
YZ = YEQ + 62
XT = XP + DH * S + 320
CW, CH = XT + DH * S + 120, YZ + S + 150
XN, XU = 270, 720                          # diagram: input nodes, units


def node_y_x(i):
    return YW + (i + 0.5) * S


def node_y_h(k):
    return YHH + (k + 0.5) * S


def unit_y(j):
    mid = (YW + YHH + DH * S) / 2
    return mid + (j - (DH - 1) / 2) * 150


def draw(k):
    f = Fig(CW, CH, S)
    c = f.c
    # ---------------- diagram (left)
    for j in range(DH):
        for i in range(D):
            col = BLUE if k >= 3 else "#e3e3e3"
            c.ax.plot([XN, XU], [node_y_x(i), unit_y(j)], color=col, lw=1.2 if k >= 3 else 1.0,
                      alpha=0.55 if k >= 3 else 1, zorder=1)
        for i in range(DH):
            col = TERRA if k >= 4 else "#e3e3e3"
            c.ax.plot([XN, XU], [node_y_h(i), unit_y(j)], color=col, lw=1.2 if k >= 4 else 1.0,
                      alpha=0.6 if k >= 4 else 1, zorder=1)
    for i in range(D):
        c.ax.add_patch(Circle((XN, node_y_x(i)), 19, fc=grey(X[i]) if k >= 2 else "white", ec=INK, lw=2, zorder=3))
    for i in range(DH):
        c.ax.add_patch(Circle((XN, node_y_h(i)), 19, fc=grey(HP[i], 0.78) if k >= 4 else "white", ec=INK, lw=2,
                              zorder=3))
    for j in range(DH):
        y = unit_y(j)
        if k >= 7:
            c.node((XU, y), r=40, icon="tanh", fc=grey(HT[j], 0.7, 0.5), lw=3.5, icon_color=ACT)
        else:
            c.node((XU, y), r=40, lw=3.5, label=r"$\Sigma$" if k >= 5 else None, fs=24)
    c.text(XN - 60, node_y_x(D / 2 - 0.5), r"$\mathbf{x}_t$", fs=30, ha="right")
    c.text(XN - 60, node_y_h(DH / 2 - 0.5), r"$\mathbf{h}_{t-1}$", fs=30, ha="right")
    c.text(XU, unit_y(0) - 95, r"$\mathbf{h}_t$", fs=30)
    # ---------------- matrices (right)
    opc = lambda on: DARK if on else LIGHTOP                        # noqa: E731
    # names: full name on top (black), indexed piece below (coloured / grey)
    c.text(XX + D * S / 2, YX - 105, r"$\mathbf{X}$", fs=30)
    c.text(XX + D * S / 2, YX - 50, r"$\mathbf{x}_t$", fs=27, color=DARK)
    c.text(XHP + DH * S / 2, YH - 105, r"$\mathbf{H}$", fs=30)
    c.text(XHP + DH * S / 2, YH - 50, r"$\mathbf{h}_{t-1}$", fs=27, color=DARK)
    c.text(XW + DH * S / 2, YW - 48, r"$\mathbf{W}_{xh}$", fs=30, color=BLUE)
    c.text(XW + DH * S / 2, YHH + DH * S + 48, r"$\mathbf{W}_{hh}$", fs=30, color=TERRA)
    f.grid(XX, YX, X[None], lambda i, j, v: grey(v), show=k >= 2)
    f.grid(XHP, YH, HP[None], lambda i, j, v: grey(v, 0.78), show=k >= 4)
    f.grid(XW, YW, WXH, lambda i, j, v: wshade(BLUE, j, DH), show=k >= 3)
    f.grid(XW, YHH, WHH, lambda i, j, v: wshade(TERRA, j, DH), show=k >= 4)
    c.text(XX + D * S + 55, YX + S / 2, r"$\times$", fs=34, color=opc(k >= 3))
    c.text(XHP + DH * S + 55, YH + S / 2, r"$\times$", fs=34, color=opc(k >= 4))
    xeq = XP - 85
    c.text(xeq, YX + S / 2, r"$=$", fs=34, color=opc(k >= 3))
    c.text(xeq, YH + S / 2, r"$=$", fs=34, color=opc(k >= 4))
    # the addition column: three vectors, big plus signs between them, then = z
    f.grid(XP, YX, P1[None], lambda i, j, v: grey(v), show=k >= 3)
    f.grid(XP, YH, P2[None], lambda i, j, v: grey(v), show=k >= 4)
    f.grid(XP, YB, BH[None], lambda i, j, v: tint(MUTED, 0.25), show=k >= 5)
    c.text(XP + DH * S + 22, YX + S / 2, r"$\mathbf{x}_t\mathbf{W}_{xh}$", fs=24, ha="left", color=DARK)
    c.text(XP + DH * S + 22, YH + S / 2, r"$\mathbf{h}_{t-1}\mathbf{W}_{hh}$", fs=24, ha="left", color=DARK)
    c.text(XP + DH * S + 22, YB + S / 2, r"$\mathbf{b}_h$", fs=26, ha="left", color=DARK)
    xm = XP + DH * S / 2
    plus_on = k >= 5
    for yy in (YPLUS1, (YH + S + YB) / 2):
        c.text(xm, yy, r"$+$", fs=58, color=ACT if k == 5 else opc(plus_on))
        if k == 5:
            f.ring(xm, yy, 88, 88)
    c.text(xm, YEQ, r"$=$", fs=58, color=opc(k >= 6))
    f.grid(XP, YZ, Z[None], lambda i, j, v: grey(v), show=k >= 6)
    c.text(XP - 30, YZ + S / 2, r"$\mathbf{z}_t$", fs=30, ha="right")
    if k >= 6:
        c.text(XP + DH * S / 2, YZ + S + 40, r"$\mathrm{pre\text{-}activation}$", fs=22, color=MUTED)
    # the activation: a red arrow labelled tanh(.)
    ax0, ax1 = XP + DH * S + 30, XT - 30
    acol = ACT if k >= 7 else LIGHTOP
    c.ax.annotate("", xy=(ax1, YZ + S / 2), xytext=(ax0, YZ + S / 2),
                  arrowprops=dict(arrowstyle="-|>", color=acol, lw=4, mutation_scale=36), zorder=4)
    c.text((ax0 + ax1) / 2, YZ + S / 2 - 46, r"$\tanh(\cdot)$", fs=30, color=acol)
    f.grid(XT, YZ, HT[None], lambda i, j, v: grey(v, 0.66, 0.5), show=k >= 7)
    c.text(XT + DH * S / 2, YZ - 46, r"$\mathbf{h}_t$", fs=30)
    if k >= 7:
        c.text(XT + DH * S / 2, YZ + S + 40, r"$\mathrm{activation:\ the\ new\ state}$", fs=22, color=MUTED)
    # ---------------- highlights of the step being added
    if k == 2:
        f.box(XX, YX, 1, D)
    if k == 3:
        f.box(XX, YX, 1, D); f.box(XW, YW, D, DH, BLUE, 5); f.box(XP, YX, 1, DH)
    if k == 4:
        f.box(XHP, YH, 1, DH); f.box(XW, YHH, DH, DH, TERRA, 5); f.box(XP, YH, 1, DH)
    if k == 5:
        f.box(XP, YB, 1, DH)
    if k == 6:
        f.box(XP, YZ, 1, DH)
    if k == 7:
        f.box(XT, YZ, 1, DH)
    # ---------------- dimensions
    if k >= 8:
        yd = YX + S + 38
        xa, xb_, wa, wb = f.dims(XX + D * S / 2, yd, 1, D)
        ha, hb, hwa, hwb = f.dims(XHP + DH * S / 2, YH + S + 38, 1, DH)
        wxa, wxb, wxwa, wxwb = f.dims(XW + DH * S / 2, YW - 112, D, DH)
        wha, whb, whwa, whwb = f.dims(XW + DH * S / 2, YHH + DH * S + 112, DH, DH)
        za, zb, zwa, zwb = f.dims(XP + DH * S / 2, YZ + S + 100, 1, DH)
        f.dims(XT + DH * S / 2, YZ + S + 100, 1, DH)
        if k == 9:                                   # inner dimensions must match
            f.ring(*xb_, wb + 26, 52); f.ring(*wxa, wxwa + 26, 52); f.dotted((xb_[0], xb_[1] - 26), (wxa[0], wxa[1] + 26))
            f.ring(*hb, hwb + 26, 52); f.ring(*wha, whwa + 26, 52); f.dotted((hb[0], hb[1] + 26), (wha[0], wha[1] - 26))
        if k == 10:                                  # outer dimensions give the result
            f.ring(*xa, wa + 26, 52); f.ring(*wxb, wxwb + 26, 52)
            f.ring(*za, zwa + 26, 52); f.ring(*zb, zwb + 26, 52)
    return c


# ------------------------------------------------------------------ concatenation
def draw_concat(joined):
    S2 = 50
    f = Fig(3000, 1260, S2)
    c = f.c
    y0 = 190
    xr = 150
    gap = 0 if joined else 24
    yr = y0 + (D + DH) * S2 / 2 - S2 / 2 + gap / 2
    xcat = np.concatenate([X, HP])
    for j in range(D + DH):
        xx = xr + j * S2 + (gap if j >= D else 0)
        fc = "#e8e8e8" if joined else (grey(xcat[j]) if j < D else grey(xcat[j], 0.78))
        c.ax.add_patch(Rectangle((xx, yr), S2, S2, fc=fc, ec="#8a8a8a", lw=1.4, zorder=2))
    wr = xr + (D + DH) * S2 + gap
    if not joined:
        c.text(xr + D * S2 / 2, yr - 46, r"$\mathbf{x}_t$", fs=28)
        c.text(xr + D * S2 + gap + DH * S2 / 2, yr - 46, r"$\mathbf{h}_{t-1}$", fs=28)
    else:
        brace(c, xr, xr + D * S2, yr - 18, BLUE, r"$\mathbf{x}_t$", up=True)
        brace(c, xr + D * S2, wr, yr - 18, TERRA, r"$\mathbf{h}_{t-1}$", up=True)
    c.text((xr + wr) / 2, yr + S2 + 46, r"$[\mathbf{x}_t,\ \mathbf{h}_{t-1}]$", fs=26, color=DARK)
    c.text((xr + wr) / 2, yr + S2 + 96, rf"$1 \times {D + DH}$", fs=24, color=MUTED)
    xw = wr + 120
    c.text(xw - 60, yr + S2 / 2, r"$\times$", fs=34, color=DARK)
    if joined:
        f.grid(xw, y0, np.zeros((D + DH, DH)), lambda i, j, v: "#e8e8e8")
        brace_v(c, y0, y0 + D * S2, xw + DH * S2 + 18, BLUE, r"$\mathbf{W}_{xh}$")
        brace_v(c, y0 + D * S2, y0 + (D + DH) * S2, xw + DH * S2 + 18, TERRA, r"$\mathbf{W}_{hh}$")
    else:
        f.grid(xw, y0, WXH, lambda i, j, v: wshade(BLUE, j, DH))
        f.grid(xw, y0 + D * S2 + gap, WHH, lambda i, j, v: wshade(TERRA, j, DH))
        c.text(xw + DH * S2 + 22, y0 + D * S2 / 2, r"$\mathbf{W}_{xh}$", fs=26, color=BLUE, ha="left")
        c.text(xw + DH * S2 + 22, y0 + D * S2 + gap + DH * S2 / 2, r"$\mathbf{W}_{hh}$", fs=26, color=TERRA, ha="left")
    c.text(xw + DH * S2 / 2, y0 - 46, r"$\mathbf{W}$", fs=28)
    c.text(xw + DH * S2 / 2, y0 + (D + DH) * S2 + gap + 46, rf"${D + DH} \times {DH}$", fs=24, color=MUTED)
    xb = xw + DH * S2 + 260
    c.text(xb - 70, yr + S2 / 2, r"$+$", fs=34, color=DARK)
    f.grid(xb, yr, BH[None], lambda i, j, v: tint(MUTED, 0.25))
    c.text(xb + DH * S2 / 2, yr - 46, r"$\mathbf{b}_h$", fs=28)
    c.text(xb + DH * S2 / 2, yr + S2 + 46, rf"$1 \times {DH}$", fs=24, color=MUTED)
    xz = xb + DH * S2 + 120
    c.text(xz - 60, yr + S2 / 2, r"$=$", fs=34, color=DARK)
    f.grid(xz, yr, Z[None], lambda i, j, v: grey(v))
    c.text(xz + DH * S2 / 2, yr - 46, r"$\mathbf{z}_t$", fs=28)
    c.text(xz + DH * S2 / 2, yr + S2 + 46, rf"$1 \times {DH}$", fs=24, color=MUTED)
    xh = xz + DH * S2 + 260
    c.ax.annotate("", xy=(xh - 25, yr + S2 / 2), xytext=(xz + DH * S2 + 25, yr + S2 / 2),
                  arrowprops=dict(arrowstyle="-|>", color=ACT, lw=4, mutation_scale=32), zorder=4)
    c.text((xz + DH * S2 + xh) / 2, yr + S2 / 2 - 42, r"$\tanh(\cdot)$", fs=26, color=ACT)
    f.grid(xh, yr, HT[None], lambda i, j, v: grey(v, 0.66, 0.5))
    c.text(xh + DH * S2 / 2, yr - 46, r"$\mathbf{h}_t$", fs=28)
    c.text(xh + DH * S2 / 2, yr + S2 + 46, rf"$1 \times {DH}$", fs=24, color=MUTED)
    return c


def brace(c, x0, x1, y, color, label, up=True):
    xs = np.linspace(x0 + 4, x1 - 4, 200)
    t = (xs - x0) / (x1 - x0)
    h = 22
    yy = y - h * (1 - np.abs(np.cos(np.pi * t)) ** 0.15) * 0 - h * (np.minimum(t, 1 - t) * 2) ** 0.2
    c.ax.plot(xs, yy, color=color, lw=3.2, zorder=5)
    c.text((x0 + x1) / 2, y - h - 34, label, fs=27, color=color)


def brace_v(c, y0, y1, x, color, label):
    ys = np.linspace(y0 + 4, y1 - 4, 200)
    t = (ys - y0) / (y1 - y0)
    h = 22
    xx = x + h * (np.minimum(t, 1 - t) * 2) ** 0.2
    c.ax.plot(xx, ys, color=color, lw=3.2, zorder=5)
    c.text(x + h + 16, (y0 + y1) / 2, label, fs=27, color=color, ha="left")


# ------------------------------------------------------------------ batch
def draw_batch(k):
    s = 44
    f = Fig(3000, 820, s)
    c = f.c
    I = 2
    yc = 330
    Xb = np.vstack([rng2.uniform(-1, 1, D) for _ in range(N)]); Xb[I] = X
    Hb = np.vstack([np.tanh(rng2.normal(0, .5, DH)) for _ in range(N)]); Hb[I] = HP
    Ht = np.tanh(Xb @ WXH + Hb @ WHH + BH)
    yX = yc - N * s / 2
    rowshow = lambda i: k >= 2 or i == I                                 # noqa: E731

    def g(x0, y0, vals, fc, rows_all=True):
        for i in range(vals.shape[0]):
            f.grid(x0, y0 + i * s, vals[i][None], fc, show=(not rows_all) or rowshow(i))

    def lab(x0, cols, top, name, sub, shape):
        c.text(x0 + cols * s / 2, top - 85, name, fs=28)
        if sub:
            c.text(x0 + cols * s / 2, top - 38, sub, fs=24, color=DARK)
        if k >= 3:
            c.text(x0 + cols * s / 2, yc + D * s / 2 + 55, shape, fs=24, color=MUTED)

    x = 140
    g(x, yX, Xb, lambda i, j, v: grey(v)); lab(x, D, yX, r"$\mathbf{X}_t$", r"$\mathbf{x}_{i,t}$", rf"$n \times {D}$")
    f.box(x, yX + I * s, 1, D, DARK, 3.5)
    x += D * s + 100; c.text(x - 50, yc, r"$\times$", fs=32, color=DARK)
    f.grid(x, yc - D * s / 2, WXH, lambda i, j, v: wshade(BLUE, j, DH))
    c.text(x + DH * s / 2, yc - D * s / 2 - 40, r"$\mathbf{W}_{xh}$", fs=28, color=BLUE)
    if k >= 3:
        c.text(x + DH * s / 2, yc + D * s / 2 + 55, rf"${D} \times {DH}$", fs=24, color=MUTED)
    x += DH * s + 100; c.text(x - 50, yc, r"$+$", fs=40, color=DARK)
    g(x, yX, Hb, lambda i, j, v: grey(v, 0.78)); lab(x, DH, yX, r"$\mathbf{H}_{t-1}$", r"$\mathbf{h}_{i,t-1}$",
                                                    rf"$n \times {DH}$")
    f.box(x, yX + I * s, 1, DH, DARK, 3.5)
    x += DH * s + 100; c.text(x - 50, yc, r"$\times$", fs=32, color=DARK)
    f.grid(x, yc - DH * s / 2, WHH, lambda i, j, v: wshade(TERRA, j, DH))
    c.text(x + DH * s / 2, yc - D * s / 2 - 40, r"$\mathbf{W}_{hh}$", fs=28, color=TERRA)
    if k >= 3:
        c.text(x + DH * s / 2, yc + D * s / 2 + 55, rf"${DH} \times {DH}$", fs=24, color=MUTED)
    x += DH * s + 100; c.text(x - 50, yc, r"$+$", fs=40, color=DARK)
    f.grid(x, yc - s / 2, BH[None], lambda i, j, v: tint(MUTED, 0.25))
    c.text(x + DH * s / 2, yc - D * s / 2 - 40, r"$\mathbf{b}_h$", fs=28)
    if k >= 3:
        c.text(x + DH * s / 2, yc + D * s / 2 + 55, rf"$1 \times {DH}$", fs=24, color=MUTED)
    x += DH * s + 230
    c.ax.annotate("", xy=(x - 25, yc), xytext=(x - 205, yc),
                  arrowprops=dict(arrowstyle="-|>", color=ACT, lw=4, mutation_scale=32), zorder=4)
    c.text(x - 115, yc - 42, r"$\tanh(\cdot)$", fs=26, color=ACT)
    g(x, yX, Ht, lambda i, j, v: grey(v, 0.66, 0.5)); lab(x, DH, yX, r"$\mathbf{H}_t$", r"$\mathbf{h}_{i,t}$",
                                                         rf"$n \times {DH}$")
    f.box(x, yX + I * s, 1, DH, DARK, 3.5)
    return c


rng2 = np.random.default_rng(3)


# ------------------------------------------------------------------ the output step
WHY = rng.normal(0, 0.7, (DH, V))
BY = rng.normal(0, 0.2, V)
O = HT @ WHY + BY
O[2] = O.max() + 1.2                                    # 'overturned' wins
P = np.exp(O) / np.exp(O).sum()
VOC = ["the", "court", "overturned", "ban", "minister", "resigned", "river", "bank"]


def draw_out(k):
    s = 60
    f = Fig(2900, 900, s)
    c = f.c
    yc = 360
    x = 170
    f.grid(x, yc - s / 2, HT[None], lambda i, j, v: grey(v, 0.66, 0.5))
    c.text(x + DH * s / 2, yc - 80, r"$\mathbf{h}_t$", fs=30)
    if k >= 4:
        c.text(x + DH * s / 2, yc + s / 2 + 44, rf"$1 \times {DH}$", fs=24, color=MUTED)
    x += DH * s + 110; c.text(x - 55, yc, r"$\times$", fs=34, color=DARK if k >= 2 else LIGHTOP)
    f.grid(x, yc - DH * s / 2, WHY, lambda i, j, v: wshade(OCHRE, j, V), show=k >= 2)
    c.text(x + V * s / 2, yc - DH * s / 2 - 46, r"$\mathbf{W}_{hy}$", fs=30, color=OCHRE)
    if k >= 4:
        c.text(x + V * s / 2, yc + DH * s / 2 + 44, rf"${DH} \times V$", fs=24, color=MUTED)
    x += V * s + 110; c.text(x - 55, yc, r"$+$", fs=40, color=DARK if k >= 2 else LIGHTOP)
    f.grid(x, yc - s / 2, BY[None], lambda i, j, v: tint(MUTED, 0.25), show=k >= 2)
    c.text(x + V * s / 2, yc - 80, r"$\mathbf{b}_y$", fs=30)
    if k >= 4:
        c.text(x + V * s / 2, yc + s / 2 + 44, r"$1 \times V$", fs=24, color=MUTED)
    x += V * s + 110; c.text(x - 55, yc, r"$=$", fs=34, color=DARK if k >= 2 else LIGHTOP)
    f.grid(x, yc - s / 2, O[None], lambda i, j, v: grey(v / 3), show=k >= 2)
    c.text(x + V * s / 2, yc - 80, r"$\mathbf{o}_t$", fs=30)
    c.text(x + V * s / 2, yc + s / 2 + 44 + (50 if k >= 4 else 0), r"$\mathrm{logits}$", fs=22, color=MUTED)
    if k >= 4:
        c.text(x + V * s / 2, yc + s / 2 + 44, r"$1 \times V$", fs=24, color=MUTED)
    xo = x + V * s
    # softmax: below, pointing down to the probabilities
    yp = yc + 250
    acol = ACT if k >= 3 else LIGHTOP
    c.ax.annotate("", xy=(xo - V * s / 2, yp - 20), xytext=(xo - V * s / 2, yc + s / 2 + (130 if k >= 4 else 80)),
                  arrowprops=dict(arrowstyle="-|>", color=acol, lw=4, mutation_scale=32), zorder=4)
    c.text(xo - V * s / 2 + 30, (yp + yc + s / 2 + 110) / 2, r"$\mathrm{softmax}(\cdot)$", fs=26, color=acol, ha="left")
    xp = xo - V * s
    for j in range(V):
        fc = grey(P[j] * 1.4, 0.92, 0.7) if k >= 3 else "white"
        c.ax.add_patch(Rectangle((xp + j * s, yp + 30), s, s, fc=fc, ec="#8a8a8a" if k >= 3 else "#c9c9c9", lw=1.4,
                                 ls="-" if k >= 3 else (0, (3, 3)), zorder=2))
        c.text(xp + (j + .5) * s, yp + 30 + s + 18, rf"$\mathit{{{VOC[j]}}}$", fs=17, color=DARK, rotation=40,
               ha="right", va="top")
    if k >= 3:
        f.box(xp + 2 * s, yp + 30, 1, 1, INK, 4.5)
        c.text(xp + 2.5 * s, yp + 30 - 26, rf"${P[2]:.2f}$", fs=22, color=INK)
    c.text(xp - 30, yp + 30 + s / 2, r"$\hat{\mathbf{y}}_t$", fs=30, ha="right")
    if k >= 4:
        c.text(xp + V * s + 22, yp + 30 + s / 2, r"$1 \times V$", fs=24, color=MUTED, ha="left")
    return c


if __name__ == "__main__":
    ims = []
    for k in range(1, 11):
        ims.append(snap(draw(k), f"{NAME}-{k}"))
    draw(10).save(NAME, OUT)
    write_gif(ims, [1400] * 9 + [3000], f"{NAME}.gif")
    for k, joined in ((1, False), (2, True)):
        snap(draw_concat(joined), f"{NAME}-concat-{k}")
    for k in (1, 2, 3):
        snap(draw_batch(k), f"{NAME}-batch-{k}")
    for k in (1, 2, 3, 4):
        snap(draw_out(k), f"{NAME}-out-{k}")
    print("z =", np.round(Z, 2), "h_t =", np.round(HT, 2), "p(overturned) =", round(P[2], 2))
