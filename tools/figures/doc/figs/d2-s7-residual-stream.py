"""d2-s7-residual-stream: the residual connection as a transformer uses it, linked back to Day 1's residual block
(assets/figures/d1-s4b-a-residual-block.png: input x on top, a teal "learned correction" F(x), a red identity skip,
F(x) + x). One canvas, four frames:
  -1  Day 1's block, redrawn small on the left in its own colours (teal F, red skip)
  -2  the same block turned on its side: the skip becomes a straight line, F a branch that reads and adds back:
      H^(l+1) = H^(l) + F(H^(l))
  -3  in a transformer: one stream (n x d everywhere) through two blocks; each sub-layer (attention plum, MLP sage)
      reads a normalised copy and adds its result; so the stream is a running sum X + a1 + m1 + a2 + m2
  -4  backwards: the gradient runs straight along the stream (the identity term, I), with the branches' terms added
      on top: dH^(l+1)/dH^(l) = I + dF/dH^(l), so it reaches the first layers undiminished ("the highway")
d2-s7-residual-stream-alt: the highway with numbers: size of the gradient reaching each layer of a 32-layer stack
  (width 64, random weights at initialisation, gain 0.8, fixed seed), plain h <- tanh(hW) against residual
  h <- h + 0.25 tanh(hW), same weights; computed here with numpy (backprop by hand), log scale.
Colours: Day 1's teal and red only in the recalled block; the transformer part in the S6 grammar (stream dark grey,
attention plum, MLP sage, norm grey); the gradient is a dashed dark arrow."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_ATT, C_MLP, TEAL, tint, W, T, arr, line, plus,
                          rbox, cells, snap, write_gif)
from matplotlib.patches import FancyArrowPatch

D1_RED = "#a8001e"          # the skip in Day 1's figure
D1_TEAL = TEAL
STREAM = "#3a3a3a"
GREYN = "#8a8a8a"
CW, CH = 2440, 1220


def d1_block(c, faded=False):
    """Day 1's residual block, vertical, x 70..720."""
    k = .45 if faded else 1.0
    red, teal = tint(D1_RED, k), tint(D1_TEAL, k)
    ink = "#9a9a9a" if faded else INK
    x, xs = 330, 620                                   # main path, skip path
    rbox(c, x, 250, 200, 80, r"$x$", ec=ink, fc="white", lw=3.6, fs=32, color=ink)
    line(c, (x, 290), (x, 410), color=ink, lw=3.6)
    c.ax.plot([x], [350], "o", ms=14, color=red, zorder=6)
    rbox(c, x, 520, 330, 210, None, ec=teal, fc=tint(D1_TEAL, .12 * k), lw=4, r=18)
    c.text(x, 485, r"$F$", fs=36, color=ink)
    c.text(x, 545, W("two layers"), fs=25, color=MUTED if not faded else "#b5b5b5")
    c.text(x - 190, 520, r"$F(x)$", fs=30, color=teal, ha="right")
    arr(c, (x, 625), (x, 728), color=ink, lw=3.6, head=24)
    plus(c, x, 770, r=40, color=ink, lw=4.2)
    line(c, (x, 350), (xs, 350), color=red, lw=4.2)
    line(c, (xs, 350), (xs, 770), color=red, lw=4.2)
    arr(c, (xs, 770), (x + 42, 770), color=red, lw=4.2, head=26)
    c.text(xs + 18, 540, r"$x$", fs=30, color=red, ha="left")
    c.text(xs + 18, 590, W("skip"), fs=25, color=red, ha="left")
    arr(c, (x, 812), (x, 900), color=ink, lw=3.6, head=24)
    c.text(x, 945, r"$F(x) + x$", fs=30, color=ink)
    c.text(x, 1000, W("same shape as") + r"$\ x$", fs=25, color=MUTED if not faded else "#b5b5b5")
    c.text(395, 150, W("Day 1: a residual block"), fs=27, color=ink)


def side(c, faded=False):
    """The same block on its side: x 850..2380, y 200..560."""
    k = .45 if faded else 1.0
    red, teal = tint(D1_RED, k), tint(D1_TEAL, k)
    ink = "#9a9a9a" if faded else INK
    ys, yb = 480, 270
    x0, x1, xt, xp = 900, 2330, 1050, 1900
    c.text(x0 - 10, ys - 70, r"$H^{(\ell)}$", fs=30, color=ink, ha="left")
    c.text(x1, ys - 70, r"$H^{(\ell+1)}$", fs=30, color=ink, ha="right")
    line(c, (x0, ys), (x1 - 40, ys), color=red, lw=7, z=2)
    arr(c, (x1 - 60, ys), (x1, ys), color=red, lw=7, head=34, z=2)
    c.ax.plot([xt], [ys], "o", ms=15, color=red, zorder=6)
    line(c, (xt, ys), (xt, yb), color="#6a6a6a", lw=3.6)
    arr(c, (xt, yb), (1290, yb), color="#6a6a6a", lw=3.6, head=24)
    rbox(c, 1475, yb, 370, 130, None, ec=teal, fc=tint(D1_TEAL, .12 * k), lw=4, r=18)
    c.text(1475, yb, r"$F(H^{(\ell)})$", fs=30, color=ink)
    line(c, (1660, yb), (xp, yb), color="#6a6a6a", lw=3.6)
    arr(c, (xp, yb), (xp, ys - 42), color="#6a6a6a", lw=3.6, head=24)
    plus(c, xp, ys, r=40, color=ink, lw=4.2, z=7)
    c.text(1300, ys + 50, W("the skip, straightened: a stream"), fs=26, color=red)
    c.text(2330, 170, r"$H^{(\ell+1)} = H^{(\ell)} + F(H^{(\ell)})$", fs=30, color=ink, ha="right")


YS3, YB3 = 960, 760           # the transformer stream and its branches
SUBS = [(1060, 1230, C_ATT, r"$a_1$"), (1400, 1570, C_MLP, r"$m_1$"), (1740, 1910, C_ATT, r"$a_2$"),
        (2080, 2250, C_MLP, r"$m_2$")]                 # (tap, add) per sub-layer


def transformer(c, grad=False):
    x0, x1 = 900, 2390
    glyph_x = 930
    cells(c, glyph_x - 33, YS3 - 55, (5, 3), 22, DATA, ec="#9a9a9a", lw=1.2, z=6)
    c.text(glyph_x, YS3 - 92, r"$X$", fs=32)
    line(c, (glyph_x + 40, YS3), (x1 - 40, YS3), color=STREAM, lw=8, z=2)
    arr(c, (x1 - 60, YS3), (x1, YS3), color=STREAM, lw=8, head=36, z=2)
    for t, p, col, lab in SUBS:
        c.ax.plot([t], [YS3], "o", ms=14, color=STREAM, zorder=6)
        line(c, (t, YS3), (t, YB3), color="#6a6a6a", lw=3.4)
        rbox(c, t, (YS3 + YB3) / 2 + 8, 70, 48, None, ec=GREYN, fc="white", lw=2.6, r=8, z=4)   # the norm, small
        arr(c, (t, YB3), ((t + p) / 2 - 50, YB3), color="#6a6a6a", lw=3.4, head=20)
        rbox(c, (t + p) / 2, YB3, 100, 100, lab, ec=col, fc=tint(col, .18), lw=3.8, fs=32, r=12)
        line(c, ((t + p) / 2 + 50, YB3), (p, YB3), color="#6a6a6a", lw=3.4)
        arr(c, (p, YB3), (p, YS3 - 32), color="#6a6a6a", lw=3.4, head=20)
        plus(c, p, YS3, r=30, lw=3.8, z=7)
    for xa, xb, lab in ((1030, 1600, W("block 1")), (1710, 2280, W("block 2"))):
        c.ax.plot([xa, xa, xb, xb], [YB3 - 90, YB3 - 110, YB3 - 110, YB3 - 90], color="#8a8a8a", lw=2.6)
        c.text((xa + xb) / 2, YB3 - 140, lab, fs=25, color=MUTED)
    if not grad:
        c.text(1660, YS3 + 85, r"$n \times d$" + W(" all along: each sub-layer reads a copy, adds its result"), fs=26,
               color=MUTED)
        c.text(1660, YS3 + 160, r"$X_{\mathrm{out}} = X + a_1 + m_1 + a_2 + m_2$" + W(": a running sum"), fs=28)
    else:
        ya = YS3 + 50
        c.ax.add_patch(FancyArrowPatch((x1 - 30, ya), (x0 + 40, ya), arrowstyle="-|>", mutation_scale=34, lw=5.5,
                                       color=INK, ls=(0, (6, 3)), zorder=8, shrinkA=0, shrinkB=0))
        for t, p, col, lab in SUBS:                 # each branch adds its own term, back through the sub-layer
            gx0, gx1, gy = t + 16, p - 16, YB3 + 66
            c.ax.plot([gx1, gx1, gx0, gx0], [YS3 - 34, gy, gy, YS3 - 46], color="#8a8a8a", lw=2.4, ls=(0, (4, 3)),
                      zorder=8)
            arr(c, (gx0, YS3 - 50), (gx0, YS3 - 24), color="#8a8a8a", lw=2.4, head=14, z=8)
        c.text(1660, YS3 + 110, W("gradient: straight along the stream, plus the branches' terms"), fs=26,
               color=DARK)
        c.text(1660, YS3 + 180, r"$\partial H^{(\ell+1)} / \partial H^{(\ell)} = I + \partial F / \partial H^{(\ell)}$",
               fs=30)


def draw(k):
    c = Canvas(CW, CH)
    caps = ["Day 1: copy the input, add a learned correction",
            "turn it on its side: the skip is a straight stream, $F$ a branch that reads it and adds back",
            "a transformer: one stream, every sub-layer reads a copy and adds its result",
            "backwards, the gradient has a highway: the identity carries it through every layer"]
    c.text(CW / 2, 60, T(caps[k - 1]), fs=30)
    d1_block(c, faded=k >= 3)
    if k >= 2:
        side(c, faded=k >= 3)
        arr(c, (760, 520), (870, 470), color="#9a9a9a", lw=3, head=22, rad=-0.2)
    if k >= 3:
        transformer(c, grad=k >= 4)
    return c


def gradients():
    rng = np.random.default_rng(0)
    d, L, gain, a = 64, 32, 0.8, 0.25
    Ws = [rng.normal(0, gain / np.sqrt(d), (d, d)) for _ in range(L)]
    h0 = rng.normal(0, 1, (1, d))
    out = {}
    for name, res in (("plain", False), ("residual", True)):
        hs = [h0]
        for Wl in Ws:
            hs.append(hs[-1] + a * np.tanh(hs[-1] @ Wl) if res else np.tanh(hs[-1] @ Wl))
        g = np.ones((1, d)) / np.sqrt(d)                      # gradient of size 1 at the top
        norms = [1.0]
        for l in range(L - 1, -1, -1):
            z = hs[l] @ Ws[l]
            back = (g * (1 - np.tanh(z) ** 2)) @ Ws[l].T
            g = g + a * back if res else back
            norms.append(float(np.linalg.norm(g)))
        out[name] = np.array(norms[::-1])                     # index = layer, 0 = input end
    return out


def draw_alt():
    import matplotlib.pyplot as plt
    from plot_style import arrow_axes
    g = gradients()
    fig = plt.figure(figsize=(2440 / 150, 1100 / 150), dpi=150)
    ax = fig.add_axes([0.12, 0.17, 0.62, 0.68])
    L = len(g["plain"]) - 1
    xs = np.arange(L + 1)                                     # layers below the output
    res, pla = g["residual"][::-1], g["plain"][::-1]
    ax.plot(xs, res, color=STREAM, lw=4.5, zorder=3)
    ax.plot(xs, pla, color="#a8a8a8", lw=4.5, zorder=2)
    arrow_axes(ax, (0, L + 0.5), (1e-4, 10), xticks=[0, 8, 16, 24, 32], yticks=[1e-4, 1e-3, 1e-2, 1e-1, 1, 10],
               yticklabels=[r"$0.0001$", r"$0.001$", r"$0.01$", r"$0.1$", r"$1$", r"$10$"],
               xticklabels=[r"$0$", r"$8$", r"$16$", r"$24$", r"$32$"], fs_tick=24, log_y=True)
    ax.minorticks_off()
    ax.set_xlabel(W("layers below the output"), fontsize=26, labelpad=12)
    ax.set_ylabel(W("size of the gradient"), fontsize=26, labelpad=12)
    ax.text(L + 1.2, res[-1], W("residual") + rf"$:\ {res[-1]:.2f}$", fontsize=26, color=STREAM, va="center")
    ax.text(L + 1.2, pla[-1], W("plain") + rf"$:\ {pla[-1]:.4f}$", fontsize=26, color="#8a8a8a", va="center")
    fig.text(0.5, 0.94, T("the gradient arriving at each layer of a 32-layer stack, from size 1 at the top"),
             fontsize=28, ha="center")
    fig.text(0.86, 0.5, W("same weights;") + "\n" + W("the residual stack") + "\n" + W("adds") + r"$\ x$" + W(" back"),
             fontsize=24, color=MUTED, ha="center", va="center", linespacing=1.6)
    fig.savefig(f"{OUT}/d2-s7-residual-stream-alt.png", dpi=250, facecolor="white")
    fig.savefig(f"{OUT}/d2-s7-residual-stream-alt.svg", facecolor="white")
    plt.close(fig)
    return g


if __name__ == "__main__":
    name = "d2-s7-residual-stream"
    frames, durs = [], []
    for k in range(1, 5):
        frames.append(snap(draw(k), f"{name}-{k}"))
        durs.append(2800 if k < 4 else 5000)
    draw(4).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    g = draw_alt()
    print("gradient at layer 0: plain", g["plain"][0], "residual", g["residual"][0])
