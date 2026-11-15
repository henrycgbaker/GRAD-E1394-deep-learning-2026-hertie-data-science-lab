"""
Six architecture diagrams in the standard NN-diagram style (see nn_style.py):
CNN, RNN, LSTM, U-Net, GNN, Transformer block.

Run:  python gen_architectures.py [outdir]
Writes s1-arch-<name>.svg / .png for each. Every position, size and label is a variable here.
"""
import sys
import numpy as np
from nn_style import (Canvas, ARROW, ARROW_LIGHT, ARROW_DARK, MUTED, EDGE,
                      BLUE, TEAL, OCHRE, TERRA, PLUM, SAGE)

ICON_GREY = "#7a7a7a"
OUT = sys.argv[1] if len(sys.argv) > 1 else "."


def title(c, s):
    c.text(30, 48, rf"$\mathbf{{{s}}}$", fs=38, ha="left")


def tag(c, x, y, s, ha="left", fs=24):
    c.text(x, y, rf"$\mathrm{{{s}}}$", fs=fs, color=MUTED, ha=ha)


# ------------------------------------------------------------------ CNN
def cnn():
    c = Canvas(1500, 960)
    title(c, r"Convolutional\ network")
    r = 38
    x0, step = 340, 110
    Y_IN, Y_CV, Y_PL, Y_OUT = 810, 570, 360, 150
    xin = [x0 + i * step for i in range(8)]
    xcv = [x0 + (j + 1) * step for j in range(6)]
    xpl = [(xcv[2 * k] + xcv[2 * k + 1]) / 2 for k in range(3)]
    xout = [xpl[0] + (xpl[2] - xpl[0]) * f for f in (0.25, 0.75)]
    wcol = [OCHRE, TEAL, PLUM]                       # w1, w2, w3: the same three weights everywhere
    # convolution: local window of 3, shared weights
    for j, xc in enumerate(xcv):
        for k in range(3):
            c.arrow((xin[j + k], Y_IN), (xc, Y_CV), r, r, color=wcol[k], lw=3.2, head=22)
    # pooling: 2 -> 1
    for k, xp in enumerate(xpl):
        for m in (0, 1):
            c.arrow((xcv[2 * k + m], Y_CV), (xp, Y_PL), r, r, lw=3.2, head=22)
    # dense head
    for xp in xpl:
        for xo in xout:
            c.arrow((xp, Y_PL), (xo, Y_OUT), r, r, lw=3.2, head=22)
    for i, x in enumerate(xin):
        c.node((x, Y_IN), r, label=rf"$x_{{{i + 1}}}$", fs=24, lw=4)
    for x in xcv:
        c.node((x, Y_CV), r, icon="sigmoid", lw=4)
    for x in xpl:
        c.node((x, Y_PL), r, label=r"$\max$", fs=15, lw=4)
    for x in xout:
        c.node((x, Y_OUT), r, icon="sigmoid", lw=4)
    # weight legend: the same three weights are used at every position
    for k, ly in enumerate((650, 705, 760)):
        c.ax.plot([60, 150], [ly, ly], color=wcol[k], lw=5, solid_capstyle="round")
        c.text(185, ly, rf"$w_{k + 1}$", fs=26, color=wcol[k], ha="left")
    for y, s in [(Y_IN, "input"), (Y_CV, "convolution"), (Y_PL, "pooling"), (Y_OUT, "dense")]:
        tag(c, 1200, y, s)
    c.save("s1-arch-cnn", OUT)


# ------------------------------------------------------------------ RNN
def rnn():
    c = Canvas(1500, 800)
    title(c, r"Recurrent\ network\ (unrolled\ in\ time)")
    xs = [400, 700, 1000, 1300]
    Y_X, Y_H, Y_Y = 690, 430, 175
    r = 62
    c.node((110, Y_H), 46, label=r"$h_0$", fs=26, lw=4, ec=TERRA)
    prev = (110, 46)
    # the weights are the same at every step (one colour each); the states change (a brighter colour per step)
    STEP = ["#f2c14e", "#ee8b60", "#6cb4d9", "#8ccf84"]
    for t, x in enumerate(xs):
        c.arrow(prev[0:1] + (Y_H,), (x, Y_H), prev[1], r, color=TERRA, lw=5.0, head=30)   # the recurrence
        c.arrow((x, Y_X), (x, Y_H), 52, r, color=BLUE, lw=5.0, head=30)      # W_x
        c.arrow((x, Y_H), (x, Y_Y), r, r, color=OCHRE, lw=5.0, head=30)    # W_y
        prev = (x, r)
    for t, x in enumerate(xs):
        c.node((x, Y_X), 52, label=rf"$x_{{{t + 1}}}$", fs=28)
        c.node((x, Y_H), r, icon="sigmoid", fc=STEP[t])
        c.node((x, Y_Y), r, icon="sigmoid", fc=STEP[t])
        c.text(x + 105, Y_H + 78, rf"$\mathbf{{h}}_{{{t + 1}}}$", fs=28)
        c.text(x + 80, Y_Y - 5, rf"$\hat{{y}}_{{{t + 1}}}$", fs=28, ha="left")
        c.text(x - 80, (Y_X + Y_H) / 2, r"$\mathbf{W}_x$", fs=28, color=BLUE)
        c.text(x - 80, (Y_H + Y_Y) / 2, r"$\mathbf{W}_y$", fs=28, color=OCHRE)
        px = x - 150 if t else 255
        c.text(px, Y_H - 45, r"$\mathbf{W}_h$", fs=28, color=TERRA)
    c.save("s1-arch-rnn", OUT)


# ------------------------------------------------------------------ LSTM
def lstm():
    c = Canvas(1300, 880)
    title(c, r"LSTM\ cell")
    Yc, Ym = 160, 340
    Yg, Yin1, Yin2 = 540, 670, 810
    rg, ro = 50, 32
    gx = {"f": 340, "i": 530, "g": 720, "o": 970}
    c.node((95, Yc), 62, label=r"$c_{t-1}$", fs=22, lw=4, ec=TEAL)
    c.node((1190, Yc), 62, label=r"$c_t$", fs=26, lw=4, ec=TEAL)
    # cell-state highway
    c.arrow((95, Yc), (gx["f"], Yc), 62, ro, color=TEAL, lw=5.5, head=30)
    c.arrow((gx["f"], Yc), (660, Yc), ro, ro, color=TEAL, lw=5.5, head=30)
    c.arrow((660, Yc), (1190, Yc), ro, 62, color=TEAL, lw=5.5, head=30)
    # gates feed the multipliers
    c.arrow((gx["f"], Yg), (gx["f"], Yc), rg, ro)
    c.arrow((gx["i"], Yg), (660, Ym), rg, ro)
    c.arrow((gx["g"], Yg), (660, Ym), rg, ro)
    c.arrow((660, Ym), (660, Yc), ro, ro)
    # output branch
    c.ax.plot([845], [Yc], "o", ms=11, color=ARROW_DARK, zorder=4)
    c.arrow((845, Yc), (845, Ym), 0, 46)
    c.arrow((845, Ym), (gx["o"], Ym), 46, ro)
    c.arrow((gx["o"], Yg), (gx["o"], Ym), rg, ro)
    c.arrow((gx["o"], Ym), (1190, Ym), ro, 62)
    # inputs to all four gates
    for src in [(95, Yin1), (95, Yin2)]:
        for k in "figo":
            c.arrow(src, (gx[k], Yg), 62, rg, color=ARROW_LIGHT, lw=2.8, head=22)
    c.node((95, Yin1), 62, label=r"$h_{t-1}$", fs=22, lw=4, ec=BLUE)
    c.node((95, Yin2), 62, label=r"$x_t$", fs=26, lw=4)
    for k, lab in zip("figo", [r"$f_t$", r"$i_t$", r"$\tilde{c}_t$", r"$o_t$"]):
        c.node((gx[k], Yg), rg, icon="sigmoid", lw=4.5)
        dx = 78 if k in "go" else -78
        c.text(gx[k] + dx, Yg - 62, lab, fs=28)
    for (x, y), sym in [((gx["f"], Yc), r"$\times$"), ((660, Yc), r"$+$"),
                        ((660, Ym), r"$\times$"), ((gx["o"], Ym), r"$\times$")]:
        c.node((x, y), ro, label=sym, fs=28, lw=4, ec=TEAL if sym == r"$+$" else EDGE)   # memory is added at +
    c.node((845, Ym), 46, icon="tanh", lw=4)
    c.node((1190, Ym), 62, label=r"$h_t$", fs=26, lw=4, ec=BLUE)
    c.save("s1-arch-lstm", OUT)


# ------------------------------------------------------------------ U-Net
def unet():
    """A proper U: encoder steps down on the left, decoder steps up on the right,
    skip connections run straight across at each resolution level."""
    c = Canvas(1600, 1000)
    title(c, r"U\text{-}Net")
    r, sp = 34, 90
    ys = [190, 410, 630]                       # three resolution levels, then the bottleneck
    Y_BOT = 850
    nodes_per = [4, 3, 2]
    xl = [330, 450, 570]                       # encoder group centres (stepping inwards)
    xr = [1270, 1150, 1030]                    # decoder group centres
    X_BOT = 800

    def group(cx, n):
        return [cx + (i - (n - 1) / 2) * sp for i in range(n)]
    enc = [group(xl[k], nodes_per[k]) for k in range(3)]
    dec = [group(xr[k], nodes_per[k]) for k in range(3)]
    bot = group(X_BOT, 1)

    def link(xa, ya, xb, yb):
        """Each unit feeds its nearest unit in the next group, and every unit there gets an input."""
        na, nb = len(xa), len(xb)
        pa = [i / max(na - 1, 1) for i in range(na)]
        pb = [j / max(nb - 1, 1) for j in range(nb)]
        edges = {(i, min(range(nb), key=lambda j: abs(pb[j] - pa[i]))) for i in range(na)}
        edges |= {(min(range(na), key=lambda i: abs(pa[i] - pb[j])), j) for j in range(nb)}
        for i, j in sorted(edges):
            c.arrow((xa[i], ya), (xb[j], yb), r, r, lw=2.8, head=20)
    for k in range(2):                         # down the encoder
        link(enc[k], ys[k], enc[k + 1], ys[k + 1])
        link(dec[k + 1], ys[k + 1], dec[k], ys[k])   # up the decoder
    link(enc[2], ys[2], bot, Y_BOT)
    link(bot, Y_BOT, dec[2], ys[2])
    for k in range(3):                         # skip connections: straight across, same level
        c.arrow((enc[k][-1], ys[k]), (dec[k][0], ys[k]), r, r, color=TERRA, lw=5.0, head=28, z=2, gap=10)
    for k in range(3):
        for x in enc[k] + dec[k]:
            end = x in (enc[k][-1], dec[k][0])
            c.node((x, ys[k]), r, icon="sigmoid", lw=4, ec=TERRA if end else EDGE)
    for x in bot:
        c.node((x, Y_BOT), r, icon="sigmoid", lw=4)
    tag(c, 330, 940, "encoder", ha="center")
    tag(c, X_BOT, 940, "bottleneck", ha="center")
    tag(c, 1270, 940, "decoder", ha="center")
    c.save("s1-arch-unet", OUT)


# ------------------------------------------------------------------ GNN
def gnn():
    c = Canvas(1560, 880)
    title(c, r"Graph\ network")
    pos = {1: (300, 410), 2: (140, 230), 3: (480, 200), 4: (500, 560), 5: (70, 470), 6: (320, 700)}
    edges = [(1, 2), (1, 3), (1, 4), (2, 5), (4, 6), (3, 4)]
    nbr = {v: {v} for v in pos}
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    dx, r = 800, 46
    L = {v: p for v, p in pos.items()}
    R = {v: (p[0] + dx, p[1]) for v, p in pos.items()}
    for a, b in edges:
        c.line(L[a], L[b], r, r, color=ARROW_LIGHT, lw=3.4)
        c.line(R[a], R[b], r, r, color=ARROW_LIGHT, lw=3.4)
    for v in pos:                      # every other node keeps (at least) its own state
        if v != 1:
            c.arrow(L[v], R[v], r, r, color="#cfcfcf", lw=2.6, head=20, z=1)
    for u in nbr[1]:                   # the highlighted node
        c.arrow(L[u], R[1], r, r, color=PLUM, lw=5.0, head=28, z=2)
    for v in pos:
        c.node(L[v], r, label=rf"$h_{v}$", fs=26, lw=4.5, ec=PLUM if v in nbr[1] else EDGE)
        c.node(R[v], r, icon="sigmoid", lw=4.5, ec=PLUM if v == 1 else EDGE, icon_color=PLUM if v == 1 else ICON_GREY)
    c.text(640, 458, r"$\mathbf{W}$", fs=32, color=PLUM)
    c.text(300, 835, r"$\mathbf{h}^{(0)}$", fs=30)
    c.text(1100, 835, r"$\mathbf{h}^{(1)}$", fs=30)
    c.save("s1-arch-gnn", OUT)


# ------------------------------------------------------------------ Transformer
def transformer():
    """One Transformer block, bottom to top, for a 4-token sentence.
    Self-attention is shown for one token ("bank"): its new representation is a weighted
    mix of every token, line weight = attention weight. Then add & norm, the per-token MLP,
    add & norm again. Residual (skip) paths in terracotta, as in the U-Net figure."""
    c = Canvas(1750, 1560)
    title(c, r"Transformer\ block")
    xs = [250, 550, 850, 1150]
    words = ["the", "river", "bank", "flooded"]
    Q = 2                                       # the highlighted token ("bank")
    alpha = [0.05, 0.60, 0.30, 0.05]            # how much "bank" attends to each token
    Y = dict(x=1400, att=1180, add1=1010, n1=880, mlp=700, add2=530, n2=400, out=230)
    r, rs = 54, 42                              # unit radius, small (+ / norm) radius

    # self-attention, shown for "bank" only (every token does the same)
    tc, wc = np.array([0x5f, 0x9c, 0x92]), np.array([0xd8, 0xd8, 0xd8])
    for j, xj in enumerate(xs):
        t = alpha[j] / max(alpha)
        col = "#%02x%02x%02x" % tuple((wc + (tc - wc) * t).astype(int))
        c.arrow((xj, Y["x"]), (xs[Q], Y["att"]), r, r, color=col, lw=2.0 + 12 * alpha[j], head=24 + 12 * t, z=2)
        d = np.array([xs[Q] - xj, Y["att"] - Y["x"]], float)
        d /= np.linalg.norm(d)
        nrm = np.array([d[1], -d[0]]) if j <= Q else np.array([-d[1], d[0]])   # label on the outer side
        p = np.array([xj, Y["x"]]) + d * (r + (35 if j == Q else 95)) + nrm * ((52 if j == Q else 30) + 40 * alpha[j])
        c.text(p[0], p[1], f"${alpha[j]:.2f}$", fs=22, color=TEAL, z=8)

    for i, x in enumerate(xs):
        # residual around attention, then around the MLP (bulging away from the attention lines)
        rad = -0.5 if i < Q else 0.5
        c.arrow((x, Y["x"]), (x, Y["add1"]), r, rs, color=TERRA, lw=3.6, head=24, rad=rad, z=1)
        c.arrow((x, Y["n1"]), (x, Y["add2"]), rs, rs, color=TERRA, lw=3.6, head=24, rad=rad, z=1)
        # main path
        c.arrow((x, Y["att"]), (x, Y["add1"]), r, rs)
        c.arrow((x, Y["add1"]), (x, Y["n1"]), rs, rs)
        c.arrow((x, Y["n1"]), (x, Y["mlp"]), rs, r)
        c.arrow((x, Y["mlp"]), (x, Y["add2"]), r, rs)
        c.arrow((x, Y["add2"]), (x, Y["n2"]), rs, rs)
        c.arrow((x, Y["n2"]), (x, Y["out"]), rs, r)

    for i, x in enumerate(xs):
        c.node((x, Y["x"]), r, label=rf"$x_{{{i + 1}}}$", fs=30)
        c.text(x, Y["x"] + 88, rf"$\mathit{{{words[i]}}}$", fs=24, color=MUTED)
        hi = i == Q
        c.node((x, Y["att"]), r, label=r"$\Sigma$", fs=30, ec=TEAL if hi else EDGE,
               label_color=TEAL if hi else EDGE)
        for k in ("add1", "add2"):
            c.node((x, Y[k]), rs, label=r"$+$", fs=26, lw=4)
        for k in ("n1", "n2"):
            c.node((x, Y[k]), rs, label=r"$\mathrm{norm}$", fs=15, lw=4)
        c.node((x, Y["mlp"]), r, icon="sigmoid")
        c.node((x, Y["out"]), r, label=rf"$h_{{{i + 1}}}$", fs=30)

    for k, s in [("x", "tokens"), ("att", r"self\text{-}attention"), ("add1", "add"), ("n1", "norm"),
                 ("mlp", r"MLP\ (per\ token)"), ("add2", "add"), ("n2", "norm"), ("out", "output")]:
        c.text(1330, Y[k], rf"$\mathrm{{{s}}}$", fs=24, color=MUTED, ha="left")
    c.save("s1-arch-transformer", OUT)


if __name__ == "__main__":
    for f in (cnn, rnn, lstm, unet, gnn, transformer):
        f()
    print("wrote", OUT)
