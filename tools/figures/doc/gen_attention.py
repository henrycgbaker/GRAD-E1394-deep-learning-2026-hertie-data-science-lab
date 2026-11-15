"""
Transformer figures in the standard NN-diagram style (see nn_style.py):
  s1-arch-transformer   the block: multi-head attention, add, layer norm, MLP, add, layer norm, x N
  s1-self-attention     every token attends to every token (network + attention-weight matrix)
  s1-multi-head         three heads look for different relations, then are mixed by W_O

Run:  python gen_attention.py [outdir]
Colours: attention = teal (one colour per query / per head in the detail figures),
residual paths = terracotta (as in the U-Net figure). Everything else grey/black.
"""
import sys
import numpy as np
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, ARROW, EDGE, MUTED, BLUE, TEAL, OCHRE, TERRA, PLUM

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
WORDS = ["the", "river", "bank", "flooded"]


def title(c, s):
    c.text(30, 48, rf"$\mathbf{{{s}}}$", fs=38, ha="left")


def tint(hexcol, t):
    """Blend a colour with white: t=1 full colour, t=0 white."""
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((255 + (h - 255) * t).astype(int))


def box(c, cx, cy, w, h, label, ec=EDGE, fc="white", lw=5.0, fs=30):
    c.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=22",
                                  fc=fc, ec=ec, lw=lw, zorder=3))
    c.text(cx, cy, label, fs=fs, z=6)


def seg(c, p, q, color=ARROW, lw=3.4, head=False):
    """Straight segment between two points; arrowhead at q if head."""
    if head:
        c.arrow(p, q, 0, 0, color=color, lw=lw, gap=0)
    else:
        c.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=1, solid_capstyle="round")


# ------------------------------------------------------------------ the block
def block():
    c = Canvas(1300, 1720)
    title(c, r"Transformer\ block")
    X = 700
    Y = dict(inp=1650, dot1=1510, att=1340, add1=1150, n1=1000, dot2=870, mlp=730, add2=560, n2=420, out=230)
    BW, BH, NW, NH, RA = 640, 130, 400, 100, 44
    XR = 1090                                   # x of the residual paths
    # main path
    seg(c, (X, Y["inp"] - 40), (X, Y["att"] + BH / 2), head=True)
    seg(c, (X, Y["att"] - BH / 2), (X, Y["add1"] + RA), head=True)
    seg(c, (X, Y["add1"] - RA), (X, Y["n1"] + NH / 2), head=True)
    seg(c, (X, Y["n1"] - NH / 2), (X, Y["mlp"] + BH / 2), head=True)
    seg(c, (X, Y["mlp"] - BH / 2), (X, Y["add2"] + RA), head=True)
    seg(c, (X, Y["add2"] - RA), (X, Y["n2"] + NH / 2), head=True)
    seg(c, (X, Y["n2"] - NH / 2), (X, Y["out"] + 20), head=True)
    # residual paths (terracotta), right-angled as in the usual block diagram
    for d, a in (("dot1", "add1"), ("dot2", "add2")):
        seg(c, (X, Y[d]), (XR, Y[d]), color=TERRA, lw=4.2)
        seg(c, (XR, Y[d]), (XR, Y[a]), color=TERRA, lw=4.2)
        seg(c, (XR, Y[a]), (X + RA, Y[a]), color=TERRA, lw=4.2, head=True)
        c.ax.plot([X], [Y[d]], "o", ms=13, color=TERRA, zorder=4)
        c.text(XR + 30, (Y[d] + Y[a]) / 2, r"$\mathrm{residual}$", fs=24, color=MUTED, ha="left")
    # boxes and adders
    box(c, X, Y["att"], BW, BH, r"$\mathrm{multi\text{-}head\ attention}$", ec=TEAL, fc=tint(TEAL, 0.14))
    box(c, X, Y["mlp"], BW, BH, r"$\mathrm{MLP,\ per\ token}$")
    for k in ("n1", "n2"):
        box(c, X, Y[k], NW, NH, r"$\mathrm{layer\ norm}$", ec="#9a9a9a", lw=3.6, fs=26)
    for k in ("add1", "add2"):
        c.node((X, Y[k]), RA, label=r"$+$", fs=30, lw=4.5)
    c.text(X - 55, Y["dot2"], r"$Z$", fs=28, color=MUTED)
    c.text(X, Y["inp"] + 20, r"$X\ \ (n \times d)$", fs=32)
    c.text(X, Y["out"] - 45, r"$X'\ \ (n \times d)$", fs=32)
    # x N bracket
    yb0, yb1, xb = Y["dot1"] + 50, Y["n2"] - 90, 250
    c.ax.plot([xb + 45, xb, xb, xb + 45], [yb0, yb0, yb1, yb1], color="#555555", lw=4.5, zorder=1)
    c.text(xb - 95, (yb0 + yb1) / 2, r"$\times N$", fs=40, color="#333333")
    c.save("s1-arch-transformer", OUT)


# ------------------------------------------------------------------ self-attention
def self_attention():
    c = Canvas(1960, 1100)
    title(c, r"Self\text{-}attention")
    QCOL = [BLUE, TEAL, PLUM, OCHRE]           # one colour per token doing the attending
    A = np.array([[0.50, 0.20, 0.20, 0.10],    # row i: how much token i attends to each token j
                  [0.10, 0.50, 0.30, 0.10],
                  [0.05, 0.60, 0.30, 0.05],
                  [0.05, 0.25, 0.50, 0.20]])
    xs = [180, 430, 680, 930]
    Y_X, Y_Z, r = 880, 300, 50
    for i in range(4):                          # arrows into z_i, coloured by i, weight by A[i, j]
        for j in range(4):
            w = A[i, j]
            c.arrow((xs[j], Y_X), (xs[i], Y_Z), r, r, color=tint(QCOL[i], 0.25 + 0.75 * w / 0.6),
                    lw=1.2 + 11 * w, head=16 + 16 * w, z=1 + w)
    for i, x in enumerate(xs):
        c.node((x, Y_X), r, label=rf"$x_{{{i + 1}}}$", fs=30)
        c.text(x, Y_X + 88, rf"$\mathit{{{WORDS[i]}}}$", fs=24, color=MUTED)
        c.node((x, Y_Z), r, label=rf"$z_{{{i + 1}}}$", fs=30, ec=QCOL[i], label_color=QCOL[i])
        c.text(x, Y_Z - 88, rf"$\mathit{{{WORDS[i]}}}$", fs=24, color=QCOL[i])
    # the same weights as a matrix: row = token attending, column = token attended to
    gx0, gy0, cell = 1300, 380, 145
    for j in range(4):
        c.text(gx0 + j * cell, gy0 - 95, rf"$\mathit{{{WORDS[j]}}}$", fs=22, color=MUTED)
    for i in range(4):
        c.text(gx0 - 80, gy0 + i * cell, rf"$\mathit{{{WORDS[i]}}}$", fs=22, color=QCOL[i], ha="right")
        for j in range(4):
            w = A[i, j]
            x, y = gx0 + j * cell, gy0 + i * cell
            c.ax.add_patch(FancyBboxPatch((x - cell / 2 + 5, y - cell / 2 + 5), cell - 10, cell - 10,
                                          boxstyle="round,pad=0,rounding_size=12",
                                          fc=tint(QCOL[i], 0.12 + 0.88 * w / 0.6), ec="none", zorder=2))
            c.text(x, y, f"${w:.2f}$", fs=20, color="white" if w >= 0.3 else "#333333", z=8)
    c.save("s1-self-attention", OUT)


# ------------------------------------------------------------------ multi-head attention
def multi_head():
    c = Canvas(1900, 1120)
    title(c, r"Multi\text{-}head\ attention")
    HCOL = [TEAL, PLUM, OCHRE]
    W = np.array([[0.05, 0.70, 0.20, 0.05],    # head 1: "bank" looks at "river"   (which kind of bank)
                  [0.05, 0.10, 0.20, 0.65],    # head 2: "bank" looks at "flooded" (what happened to it)
                  [0.60, 0.05, 0.30, 0.05]])   # head 3: "bank" looks at "the"     (grammar / position)
    cxs = [330, 950, 1570]
    Y_X, Y_H, Y_M, Y_O = 900, 620, 340, 130
    r, rh = 40, 52
    for h, cx in enumerate(cxs):
        xs = [cx + d for d in (-195, -65, 65, 195)]
        for j, x in enumerate(xs):
            w = W[h, j]
            c.arrow((x, Y_X), (cx, Y_H), r, rh, color=tint(HCOL[h], 0.25 + 0.75 * w / 0.7),
                    lw=1.2 + 11 * w, head=16 + 16 * w, z=1 + w)
        for j, x in enumerate(xs):
            c.node((x, Y_X), r, label=rf"$x_{{{j + 1}}}$", fs=24, lw=4,
                   ec=EDGE if j != 2 else "#555555")
            c.text(x, Y_X + 70, rf"$\mathit{{{WORDS[j]}}}$", fs=20, color=MUTED)
        c.node((cx, Y_H), rh, label=r"$\Sigma$", fs=28, ec=HCOL[h], label_color=HCOL[h])
        c.text(cx, Y_X + 140, rf"$\mathrm{{head\ {h + 1}}}$", fs=24, color=HCOL[h])
        c.arrow((cx, Y_H), (950, Y_M), rh, 58, color=HCOL[h], lw=4.5, head=28, z=2)
    c.node((950, Y_M), 58, label=r"$\mathbf{W}_O$", fs=28)
    c.arrow((950, Y_M), (950, Y_O), 58, 52)
    c.node((950, Y_O), 52, label=r"$z_3$", fs=30)
    c.text(1030, Y_O, r"$\mathit{bank}$", fs=24, color=MUTED, ha="left")
    c.save("s1-multi-head", OUT)


if __name__ == "__main__":
    block()
    self_attention()
    multi_head()
    print("wrote", OUT)
