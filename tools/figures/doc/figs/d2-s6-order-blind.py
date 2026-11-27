"""d2-s6-order-blind: why position must be injected.
Toy model (d2_s6_common.py): E rows for "the court overturned the ban" (5 x 4) and for its shuffle
"the ban overturned the court" (rows 0 4 2 3 1). One self-attention head, full width d_k = 4, W^Q, W^K, W^V hand-picked
below; Y = softmax(Q K^T / 2) V.
  -1  sentence 1: X = E[ids] -> self-attention -> Y
  -2  + sentence 2, its shuffle: Y comes out as the same rows, shuffled (permutation in, permutation out);
      the court row is identical in both, so the model cannot tell who overturned what
  -3  add P (sinusoidal, the 2017 formula at d = 4) to each row first: the court rows now differ
  d2-s6-order-blind-sinusoid.png  the sinusoidal P for d = 64, positions 0-59, as a heat map with positions 3 and 30
                                  picked out and drawn as curves (build on d2-s6-positional-encoding.py)
Colours: data grey; E rows blue-tinted only in their name; P terracotta; the rows to compare outlined in black.
C3 style (c3_style.block) for the three frames: square cells, light value shading, numbers kept (the figure compares
them); P keeps its terracotta as a coloured block. The sinusoid heat map is unchanged."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_E, C_P, C_A, BLUE, TERRA, tint, W, T, arr, cells,
                          outline, snap, write_gif, softmax, r2, num, E_TOY, VOCAB, sinusoid)
from c3_style import block
from c3_2b import SUF, LIFT, pglow


def c3cells(c, x0, y0, vals, S, dec=2, fs=20, weight=None):
    """A C3 block with its numbers (this figure compares the numbers)."""
    block(c, x0, y0, vals, weight=weight, S=S)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, num(vals[i, j], dec), fs=fs, z=8)

S1 = ["the", "court", "overturned", "the", "ban"]
S2 = ["the", "ban", "overturned", "the", "court"]
WQ = np.array([[0.9, -0.4, 0.3, 0.5], [0.2, 0.8, -0.6, 0.1], [-0.5, 0.3, 0.7, 0.4], [0.4, 0.1, 0.2, -0.8]])
WK = np.array([[0.6, 0.3, -0.2, 0.7], [-0.4, 0.9, 0.5, 0.1], [0.3, -0.2, 0.8, -0.5], [0.1, 0.6, 0.3, 0.9]])
WV = np.array([[0.7, 0.2, -0.3, 0.4], [-0.1, 0.8, 0.4, -0.2], [0.5, -0.4, 0.6, 0.3], [0.2, 0.3, -0.5, 0.9]])
P = r2(sinusoid(5, 4))


def ycells(c, x0, y0, vals, S, YLO, YHI, fs=19):
    """(Henry, 2026-11-27: "more grey-scale variety in the output matrices ... to show more clearly how they are the
    same, then different") the output Y on a STRETCHED grey ramp, per column: each value placed between the
    smallest and the largest value of ITS column over the outputs shown in this frame (both sentences; YLO[j]..YHI[j]), #f7f7f7 ->
    #6a6a6a, numbers white on the darkest, so rows that differ read as different shades; C3 grid and frame kept."""
    from matplotlib.patches import Rectangle
    from c3_style import GRID, FRAME
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            t = (vals[i, j] - YLO[j]) / (YHI[j] - YLO[j] + 1e-9)
            a = np.array([0xf7] * 3) + (np.array([0x6a] * 3) - 0xf7) * t
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#%02x%02x%02x" % tuple(a.astype(int)),
                                     ec=GRID, lw=1.6, zorder=2))
            c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, num(vals[i, j], 2), fs=fs, z=8,
                   color="white" if t > 0.75 else INK)
    c.ax.add_patch(Rectangle((x0, y0), vals.shape[1] * S, vals.shape[0] * S, fc="none", ec=FRAME, lw=1.9, zorder=4,
                             joinstyle="miter"))


def attn(X):
    return r2(softmax((X @ WQ) @ (X @ WK).T / 2.0) @ (X @ WV))


def E_of(sent):
    return E_TOY[[VOCAB.index(w) for w in sent]]


def yrange(k):
    """Per-column min and max over this frame's outputs (both sentences, with P on frame 3)."""
    ys = [attn(r2(E_of(s_) + P)) if k == 2 else attn(E_of(s_)) for s_ in (S1, S2)]
    return np.min([a.min(0) for a in ys], 0), np.max([a.max(0) for a in ys], 0)


S = 112
CW, CH = 2400, 1620
XL, XP, XY = 330, 980, 1800               # E[ids], P, Y
YR = [230, 990]                           # top of each sentence's matrices


def tok(w):
    return rf"$\mathit{{{w}}}$"


def draw(k):
    c = Canvas(CW, CH)
    caps = ["self-attention on one sentence: five rows in, five rows out",
            "shuffle the words: the same rows come out, shuffled; $\\mathit{court}$ gets the same vector either way",
            "add a position vector $P$ to each row first: now $\\mathit{court}$ differs between the two sentences"]
    # the sentences in `caps` sit on the slides (the line under the figure), not in the figure
    for r, sent in enumerate((S1, S2)):
        if r == 1 and k < 1:
            continue
        y0 = YR[r]
        X = E_of(sent)
        Xin = r2(X + P) if k == 2 else X
        Y = attn(Xin)
        c.text(XL - 210, y0 - 52, T(" ".join(sent).replace("court", "$\\mathbf{court}$")), fs=24, ha="left")
        for i, w in enumerate(sent):
            c.text(XL - 16 - LIFT // 3, y0 + (i + .5) * S, tok(w), fs=21, ha="right")
        pglow(c, XL, y0, 4 * S, 5 * S, C_E)                        # 2b: X = E[ids] is the product of the table E
        c3cells(c, XL, y0, X, S, dec=1, fs=20)
        c.text(XL + 2 * S, y0 + 5 * S + 34 + LIFT // 2, r"$E[\mathrm{ids}]$", fs=22, color=C_E)
        ic = sent.index("court")
        if k == 2:
            c.text((XL + 4 * S + XP) / 2 - 18, y0 + 2.5 * S, r"$+$", fs=30, color=DARK)
            c3cells(c, XP, y0, P, S, fs=19, weight=C_P)
            c.text(XP + 2 * S, y0 + 5 * S + 34, r"$P$" + W(" (position)"), fs=22, color=C_P)
            for i in range(5):
                c.text(XP - 10, y0 + (i + .5) * S, rf"${i}$", fs=17, color="#a0a0a0", ha="right")
        xa0 = (XP + 4 * S + 30) if k == 2 else (XL + 4 * S + 30)
        arr(c, (xa0, y0 + 2.5 * S), (XY - 30, y0 + 2.5 * S), color="#6a6a6a", lw=3.4, head=24)
        c.text((xa0 + XY) / 2, y0 + 2.5 * S - 36, W("self-attention"), fs=21, color=C_A)
        ycells(c, XY, y0, Y, S, *yrange(k), fs=19)
        c.text(XY + 2 * S, y0 + 5 * S + 34, r"$Y$", fs=22)
        if k >= 1:
            outline(c, XY, y0 + ic * S, 1, 4, S, color=INK, lw=4.5)
            outline(c, XL, y0 + ic * S, 1, 4, S, color=INK, lw=3)
            c.text(XY + 4 * S + 18, y0 + (ic + .5) * S, tok("court"), fs=21, ha="left")
    return c


def sinusoid_figure():
    """P for d = 64, positions 0..59 (rows), positions 3 and 30 picked out and drawn as curves."""
    d, n = 64, 60
    Pb = sinusoid(n, d)
    c = Canvas(2400, 1150)
    x0, y0, w, h = 260, 170, 760, 840
    cmap = LinearSegmentedColormap.from_list("bwt", [BLUE, "#ffffff", TERRA])
    c.ax.imshow(Pb, cmap=cmap, vmin=-1, vmax=1, extent=(x0, x0 + w, y0 + h, y0), interpolation="nearest",
                aspect="auto", zorder=1)
    c.ax.set_xlim(0, 2400); c.ax.set_ylim(1150, 0)
    rh = h / n
    picks = [(3, INK), (30, "#6a6a6a")]
    for p, col in picks:
        c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (x0 - 6, y0 + p * rh), w + 12, rh, fc="none", ec=col, lw=3.5, zorder=4))
        c.text(x0 - 20, y0 + (p + .5) * rh, rf"$\mathrm{{pos}}\ {p}$", fs=21, ha="right", color=col)
    for t in (0, 16, 32, 48, 63):
        c.text(x0 + (t + .5) * w / d, y0 + h + 30, rf"${t}$", fs=18, color=MUTED)
    c.text(x0 + w / 2, y0 + h + 75, W("dimension, ") + r"$d = 64$", fs=22, color=MUTED)
    c.text(x0 + w / 2, y0 - 50, r"$P$", fs=26)
    for t in (10, 20, 40, 50):
        c.text(x0 - 20, y0 + (t + .5) * rh, rf"${t}$", fs=17, color=MUTED, ha="right")
    # the two rows as curves
    gx0, gw = 1250, 1050
    for k, (p, col) in enumerate(picks):
        gy = 330 + k * 430
        gh = 150
        c.ax.plot([gx0, gx0 + gw], [gy, gy], color="#cfcfcf", lw=1.6, zorder=1)
        xs = gx0 + (np.arange(d) + .5) * gw / d
        ys = gy - Pb[p] * gh
        for xx, yy, v in zip(xs, ys, Pb[p]):
            c.ax.plot([xx, xx], [gy, yy], color=TERRA if v > 0 else BLUE, lw=5, solid_capstyle="butt", zorder=2)
        c.text(gx0, gy - gh - 50, rf"$\mathrm{{row\ for\ position}}\ {p}$", fs=23, ha="left", color=col)
        c.text(gx0 - 15, gy - gh, r"$1$", fs=17, color=MUTED, ha="right")
        c.text(gx0 - 15, gy + gh, r"$-1$", fs=17, color=MUTED, ha="right")
    return c

def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 140)
sinusoid_figure = _crop(sinusoid_figure, 80, 1120)


if __name__ == "__main__":
    name = "d2-s6-order-blind" + SUF
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(3)]
    draw(2).save(name, OUT)
    write_gif(frames, [3000, 3500, 5000], f"{name}.gif")
    sinusoid_figure().save(f"{name}-sinusoid", OUT)
    Y1, Y2 = attn(E_of(S1)), attn(E_of(S2))
    print("permutation check:", np.allclose(Y1[[0, 4, 2, 3, 1]], Y2))
    print("court rows with P:", attn(r2(E_of(S1) + P))[1], attn(r2(E_of(S2) + P))[4])
