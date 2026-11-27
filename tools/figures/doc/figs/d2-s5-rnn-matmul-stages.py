"""d2-s5-rnn-matmul-stages: the four stages of Day 1 S2's matrix-multiplication build, for one RNN step
    h_t = tanh([x_t, 1] W_xh' + h_{t-1} W_hh),    W_xh' = W_xh with the bias b_h folded in as its last row.
Stages (each 8 click frames; file stem d2-s5-rnn-matmul-stage<N>-<k>.png):
  1  one observation x one hidden unit      2  one observation x a layer (6 units)
  3  a batch (4 rows) x one hidden unit     4  a batch x a layer
Network diagram on the left, matrix products on the right; cells start white and fill in.
Frames: 1 placeholders; 2 x_t and W_xh filled (blue); 3 h_{t-1} and W_hh filled (terracotta), '+';
        4 z = the sum, BEFORE the activation; 5 tanh in red; 6 h_t darkens; 7 W_hy: o_t = h_t W_hy (ochre);
        8 dimensions (only here).
d = 10 input dims (11 with the folded 1), d_h = 6, V = 4 shown outputs.  Row vectors throughout."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Rectangle
from d2_common import OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint
from d2_s6_common import snap
import importlib
B = importlib.import_module("d2-s5-rnn-matmul-build".replace("-", "_")) if False else None
from importlib.machinery import SourceFileLoader
B = SourceFileLoader("rmb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2-s5-rnn-matmul-build.py")).load_module()
Fig, grey, wshade, DARK, LIGHTOP = B.Fig, B.grey, B.wshade, B.DARK, B.LIGHTOP

D, DX, DH, V, NB = 10, 11, 6, 4, 4
S = 44
rng = np.random.default_rng(11)
XB = np.hstack([rng.uniform(-1, 1, (NB, D)), np.ones((NB, 1))])
HB = np.tanh(rng.normal(0, .5, (NB, DH)))
WXH = np.vstack([rng.normal(0, .45, (D, DH)), rng.normal(0, .2, (1, DH))])   # last row = b_h
WHH = rng.normal(0, .45, (DH, DH))
WHY = rng.normal(0, .7, (DH, V))
CW, CH = 3300, 1060
XN, XU = 230, 600


def draw(R, U, k):
    f = Fig(CW, CH, S)
    c = f.c
    on = lambda kk: k >= kk                                                    # noqa: E731
    X, H = XB[:R], HB
    H = HB[:R]
    Z = X @ WXH[:, :U] + H @ WHH[:, :U]
    HT = np.tanh(Z)
    O = HT @ WHY[:U]
    yc = 400
    top = lambda rows: yc - rows * S / 2                                        # noqa: E731
    # ---------------- diagram
    ys_x = [yc - 165 + (i + .5) * 30 for i in range(DX)]
    ys_h = [top(DH) + DH * 0 + 560 + (i + .5) * 0 for i in range(DH)]
    yh0 = yc + 195
    ys_h = [yh0 + (i + .5) * 26 for i in range(DH)]
    ys_u = [yc + (j - (U - 1) / 2) * 120 for j in range(U)]
    for j in range(U):
        for y in ys_x:
            c.ax.plot([XN, XU], [y, ys_u[j]], color=BLUE if on(2) else "#e3e3e3", lw=1.1, alpha=.5 if on(2) else 1, zorder=1)
        for y in ys_h:
            c.ax.plot([XN, XU], [y, ys_u[j]], color=TERRA if on(3) else "#e3e3e3", lw=1.1, alpha=.55 if on(3) else 1, zorder=1)
    for i, y in enumerate(ys_x):
        v = X[0, i]
        c.ax.add_patch(Circle((XN, y), 14, fc=(grey(v) if on(2) else "white"), ec=INK, lw=1.8, zorder=3))
    c.text(XN, ys_x[-1], r"$1$", fs=14, color=INK)
    for i, y in enumerate(ys_h):
        c.ax.add_patch(Circle((XN, y), 14, fc=(grey(H[0, i], .78) if on(3) else "white"), ec=INK, lw=1.8, zorder=3))
    for j, y in enumerate(ys_u):
        if on(6):
            c.node((XU, y), r=34, icon="tanh", fc=grey(HT[0, j], .7, .5), lw=3.2, icon_color=ACT)
        else:
            c.node((XU, y), r=34, lw=3.2, label=r"$\Sigma$" if on(4) else None, fs=22)
    c.text(XN - 40, yc, r"$\mathbf{x}_t$", fs=28, ha="right")
    c.text(XN - 40, yh0 + 3 * 26, r"$\mathbf{h}_{t-1}$", fs=28, ha="right")
    c.text(XU, ys_u[0] - 78, r"$\mathbf{h}_t$" if U > 1 else r"$h_{t,1}$", fs=28)
    # ---------------- matrices
    gap = 95
    x = 760
    g = lambda x0, vals, fc, show: f.grid(x0, top(vals.shape[0]), vals, fc, show=show)   # noqa: E731
    nm = lambda x0, cols, rows, name, col=INK, sub=None: (                              # noqa: E731
        c.text(x0 + cols * S / 2, top(rows) - 62, name, fs=28, color=col),
        sub and c.text(x0 + cols * S / 2, top(rows) - 22, sub, fs=22, color=DARK))
    dim = lambda x0, cols, rows, r, cc: on(8) and c.text(x0 + cols * S / 2, top(rows) + rows * S + 34,   # noqa: E731
                                                         rf"${r} \times {cc}$", fs=22, color=MUTED)
    xs = {}
    xs["X"] = x; g(x, X, lambda i, j, v: grey(v) if j < D else "#d8d8d8", on(2)); nm(x, DX, R, r"$[\mathbf{x}_t,\ 1]$" if R == 1 else r"$[\mathbf{X}_t,\ \mathbf{1}]$")
    dim(x, DX, R, "1" if R == 1 else "n", DX)
    x += DX * S + gap; c.text(x - gap / 2, yc, r"$\times$", fs=32, color=DARK if on(2) else LIGHTOP)
    xs["Wxh"] = x; g(x, WXH[:, :U], lambda i, j, v: wshade(BLUE, j, DH) if i < D else tint(MUTED, .3), on(2)); nm(x, U, DX, r"$\mathbf{W}_{xh}$", BLUE)
    dim(x, U, DX, DX, U)
    x += U * S + gap; c.text(x - gap / 2, yc, r"$+$", fs=40, color=DARK if on(3) else LIGHTOP)
    xs["H"] = x; g(x, H, lambda i, j, v: grey(v, .78), on(3)); nm(x, DH, R, r"$\mathbf{h}_{t-1}$" if R == 1 else r"$\mathbf{H}_{t-1}$")
    dim(x, DH, R, "1" if R == 1 else "n", DH)
    x += DH * S + gap; c.text(x - gap / 2, yc, r"$\times$", fs=32, color=DARK if on(3) else LIGHTOP)
    xs["Whh"] = x; g(x, WHH[:, :U], lambda i, j, v: wshade(TERRA, j, DH), on(3)); nm(x, U, DH, r"$\mathbf{W}_{hh}$", TERRA)
    dim(x, U, DH, DH, U)
    x += U * S + gap + 10; c.text(x - gap / 2 - 5, yc, r"$=$", fs=34, color=DARK if on(4) else LIGHTOP)
    xs["Z"] = x; g(x, Z, lambda i, j, v: grey(v), on(4)); nm(x, U, R, r"$\mathbf{z}_t$" if R == 1 else r"$\mathbf{Z}_t$")
    dim(x, U, R, "1" if R == 1 else "n", U)
    if on(4) and U > 1:
        c.text(x + U * S / 2, top(R) + R * S + (34 if not on(8) else 70), r"$\mathrm{pre\text{-}activation}$", fs=20, color=MUTED)
    x += U * S + 60
    acol = ACT if on(5) else LIGHTOP
    c.ax.annotate("", xy=(x + 140, yc), xytext=(x + 10, yc), arrowprops=dict(arrowstyle="-|>", color=acol, lw=4, mutation_scale=32), zorder=4)
    c.text(x + 75, yc - 40, r"$\tanh(\cdot)$", fs=28, color=acol)
    x += 190
    xs["Ht"] = x; g(x, HT, lambda i, j, v: grey(v, .66, .5), on(6)); nm(x, U, R, r"$\mathbf{h}_t$" if R == 1 else r"$\mathbf{H}_t$")
    dim(x, U, R, "1" if R == 1 else "n", U)
    # ---------------- W_hy, then the NB box
    y2 = 880
    top2 = lambda rows: y2 - rows * S / 2                                       # noqa: E731
    x2 = 1500
    def g2(x0, vals, fc, show):
        f.grid(x0, top2(vals.shape[0]), vals, fc, show=show)
    g2(x2, HT, lambda i, j, v: grey(v, .66, .5), on(7))
    c.text(x2 + U * S / 2, top2(R) - 42, r"$\mathbf{h}_t$" if R == 1 else r"$\mathbf{H}_t$", fs=26, color=DARK if on(7) else LIGHTOP)
    x2 += U * S + gap; c.text(x2 - gap / 2, y2, r"$\times$", fs=32, color=DARK if on(7) else LIGHTOP)
    g2(x2, WHY[:U], lambda i, j, v: wshade(OCHRE, j, V), on(7))
    c.text(x2 + V * S / 2, top2(U) - 42, r"$\mathbf{W}_{hy}$", fs=26, color=OCHRE if on(7) else LIGHTOP)
    x2b = x2
    x2 += V * S + gap; c.text(x2 - gap / 2, y2, r"$=$", fs=34, color=DARK if on(7) else LIGHTOP)
    g2(x2, O, lambda i, j, v: grey(v / 3), on(7))
    c.text(x2 + V * S / 2, top2(R) - 42, r"$\mathbf{o}_t$" if R == 1 else r"$\mathbf{O}_t$", fs=26, color=DARK if on(7) else LIGHTOP)
    if on(8):
        c.text(1500 + U * S / 2, top2(R) + R * S + 32, rf"${'1' if R == 1 else 'n'} \times {U}$", fs=22, color=MUTED)
        c.text(x2b + V * S / 2, top2(U) + U * S + 32, rf"${U} \times V$", fs=22, color=MUTED)
        c.text(x2 + V * S / 2, top2(R) + R * S + 32, rf"${'1' if R == 1 else 'n'} \times V$", fs=22, color=MUTED)
    if on(2):
        c.ax.add_patch(Rectangle((140, 830), 1060, 150, fc="#f6f6f6", ec="#b0b0b0", lw=2, zorder=2))
        c.text(170, 865, r"$\mathbf{NB}$", fs=26, color=DARK, ha="left")
        c.text(170, 915, r"bias folded in: $\mathbf{x}_t$ ends in a $1$, and the last row", fs=22, color=DARK, ha="left")
        c.text(170, 955, r"of $\mathbf{W}_{xh}$ is $\mathbf{b}_h$; the add happens before $\tanh$", fs=22, color=DARK, ha="left")
    return c


if __name__ == "__main__":
    for n, (R, U) in enumerate([(1, 1), (1, DH), (NB, 1), (NB, DH)], 1):
        for k in range(1, 9):
            snap(draw(R, U, k), f"d2-s5-rnn-matmul-stage{n}-{k}")
