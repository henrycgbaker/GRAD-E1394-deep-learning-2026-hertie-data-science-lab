"""d2-s6-multi-head: multi-head attention with h = 2 heads on "the court overturned the ban", built in frames.
Toy model (d2_s6_common.py): X = E[ids] + P, n x d = 5 x 4; each head has its own W^Q_i, W^K_i, W^V_i (d x d/h = 4 x 2),
its own weights A_i = softmax(Q_i K_i^T / sqrt(2)) (5 x 5), and its own output head_i = A_i V_i (5 x 2);
[head_1, head_2] (5 x 4) times W^O (4 x 4) gives MHA(X) (5 x 4), the same shape as X.
The W^Q_i, W^K_i were fitted once (scipy, L-BFGS on a cross-entropy to a target pattern), rounded to 1 decimal and
written below, so that head 1 attends to the previous token and head 2 follows the grammar: each word attends to
the word it attaches to (the -> court, the -> ban: determiner to its noun; court -> overturned: subject to verb;
overturned -> ban, ban -> overturned: verb and object). Head 2 was first labelled "verb and object"; relabelled
"grammatical links" because two of its five rows are determiner -> noun. Every number shown is computed here.
Frames -1..-5: X | + head 1 | + head 2 | concatenate | x W^O = MHA(X).
Colours: W^Q blue, W^K ochre, W^V and V teal, weights A and W^O plum (attention), data grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_Q, C_K, C_V, C_A, tint, W, T, arr, line, cells, rows1,
                          outline, snap, write_gif, softmax, r2, SENT, X0_TOY)

X = X0_TOY
WQ = [np.array([[0.1, 1.9], [2.5, -1.8], [1.2, 2.7], [0.1, -2.2]]),
      np.array([[-2.5, -0.1], [1.4, -0.4], [-1.5, -2.4], [0.3, 2.1]])]
WK = [np.array([[-0.4, 2.4], [0.9, 0.4], [-1.8, 2.9], [1.9, 2.2]]),
      np.array([[2.1, 2.3], [0.7, 0.9], [-1.8, 1.8], [-1.5, -1.0]])]
WV = [np.array([[0.6, -0.2], [0.1, 0.8], [-0.5, 0.3], [0.2, 0.4]]),
      np.array([[-0.3, 0.7], [0.8, 0.1], [0.4, -0.6], [0.1, 0.3]])]
WO = np.array([[0.5, -0.3, 0.2, 0.1], [0.2, 0.6, -0.4, 0.3], [-0.1, 0.4, 0.7, -0.2], [0.3, -0.2, 0.1, 0.6]])
A = [rows1(softmax((X @ WQ[i]) @ (X @ WK[i]).T / np.sqrt(2))) for i in range(2)]
V = [r2(X @ WV[i]) for i in range(2)]
HD = [r2(A[i] @ V[i]) for i in range(2)]
CAT = np.hstack(HD)
OUTM = r2(CAT @ WO)
NAMES = ["previous token", "grammatical links"]

S = 46
CW, CH = 2720, 1330
XX, YXC = 260, 720                       # X: left edge, vertical centre
YH = [420, 1020]                         # head rows: vertical centres
XG, XA = 560, 1080                       # W glyphs, A
XV_ = XA + 5 * S + 110                   # V
XHD = XV_ + 2 * S + 120                  # head
XC = XHD + 2 * S + 200
XWO = XC + 4 * S + 90
XOUT = XWO + 160 + 90
TITLES = ["$X$: one row per token, $n \\times d = 5 \\times 4$",
          "head 1: its own $W^Q_1, W^K_1, W^V_1$, its own weights $A_1$: it tracks the previous token",
          "head 2: same $X$, other weights, another pattern: it links the words of the clause",
          "concatenate the heads side by side: $5 \\times (2 + 2) = 5 \\times 4$",
          "mix the heads with $W^O$: $\\mathrm{MHA}(X)$ is $n \\times d$ again, like $X$"]
GREYS = lambda i, j, v: "#%02x%02x%02x" % ((int(235 - 70 * min(1, abs(v) / 1.6)),) * 3)   # noqa: E731


def tok(w):
    return rf"$\mathit{{{w}}}$"


def mat_label(c, x, w, ytop, name, shape, col=INK):
    c.text(x + w / 2, ytop - 30, name, fs=26, color=col)
    c.text(x + w / 2, ytop + 5 * S + 30, shape, fs=20, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    c.text(CW / 2, 60, T(TITLES[k]), fs=26)
    # ---- X
    y0 = YXC - 2.5 * S
    cells(c, XX, y0, X, S, GREYS, numbers=False)
    for i, w in enumerate(SENT):
        c.text(XX - 16, y0 + (i + .5) * S, tok(w), fs=21, ha="right")
    mat_label(c, XX, 4 * S, y0, r"$X$", r"$n \times d$")

    for h in range(2):
        if k < h + 1:
            continue
        dim = k > h + 1 and k < 3 and False
        yc = YH[h]
        ytop = yc - 2.5 * S
        # branch from X
        arr(c, (XX + 4 * S + 12, YXC + (-40 if h == 0 else 40)), (XG - 16, yc), color="#7a7a7a", lw=3, head=22)
        # W glyphs (values as tints)
        g = 22
        for m, (Wm, col, nm) in enumerate(((WQ[h], C_Q, "Q"), (WK[h], C_K, "K"), (WV[h], C_V, "V"))):
            gx = XG + m * (2 * g + 46)
            cells(c, gx, yc - 2 * g, Wm, g, lambda i, j, v, col=col: tint(col, .15 + .7 * min(1, abs(v) / 2.9)),
                  ec="white", lw=1, numbers=False)
            outline(c, gx, yc - 2 * g, 4, 2, g, color=col, lw=2.4)
            c.text(gx + g, yc - 2 * g - 34, rf"$W^{nm}_{h + 1}$", fs=22, color=col)
        c.text(XG + 1.5 * (2 * g + 46) - 23, yc + 2 * g + 30, r"$d \times d/h$", fs=19, color=MUTED)
        c.text(XG + 1.5 * (2 * g + 46) - 23, yc + 2 * g + 62, r"$4 \times 2$", fs=19, color=MUTED)
        c.text(XG - 20, yc - 200, rf"$\mathbf{{head\ {h + 1}}}$", fs=26, ha="left", color=C_A)
        c.text(XG - 20, yc - 156, W(NAMES[h]), fs=22, ha="left", color=C_A)
        arr(c, (XG + 3 * (2 * g + 46) - 30, yc), (XA - 200, yc), color="#7a7a7a", lw=3, head=22)
        # A_h with query rows and key columns
        cells(c, XA, ytop, A[h], S, lambda i, j, v: tint(C_A, .06 + .9 * v), ec="white", lw=2.5, numbers=False)
        for i, w in enumerate(SENT):
            c.text(XA - 14, ytop + (i + .5) * S, tok(w), fs=19, ha="right")
            c.ax.text(XA + (i + .5) * S - 6, ytop - 10, tok(w), fontsize=18, ha="left", va="bottom", rotation=55,
                      rotation_mode="anchor", color=MUTED, zorder=7)
        c.text(XA + 2.5 * S, ytop + 5 * S + 30, rf"$A_{h + 1}\ \ n \times n$", fs=20, color=C_A)
        # x V_h = head_h
        c.text(XV_ - 32, yc, r"$\times$", fs=28, color=DARK)
        cells(c, XV_, ytop, V[h], S, lambda i, j, v: tint(C_V, .12 + .6 * min(1, abs(v) / 1.6)), numbers=False)
        mat_label(c, XV_, 2 * S, ytop, rf"$V_{h + 1}$", r"$n \times d/h$", col=C_V)
        c.text(XHD - 34, yc, r"$=$", fs=30, color=DARK)
        cells(c, XHD, ytop, HD[h], S, GREYS, numbers=False)
        mat_label(c, XHD, 2 * S, ytop, rf"$\mathrm{{head}}_{h + 1}$", r"$n \times d/h$")

    if k >= 3:
        y0c = YXC - 2.5 * S
        for h in range(2):
            arr(c, (XHD + 2 * S + 14, YH[h] + (30 if h == 0 else -30)), (XC - 14, y0c + (1 if h == 0 else 4) * S),
                color="#7a7a7a", lw=3, head=22)
        cells(c, XC, y0c, CAT, S, GREYS, numbers=False)
        line(c, (XC + 2 * S, y0c - 8), (XC + 2 * S, y0c + 5 * S + 8), color=INK, lw=3.5, z=8)
        c.text(XC + S, y0c - 28, r"$1$", fs=21, color=MUTED)
        c.text(XC + 3 * S, y0c - 28, r"$2$", fs=21, color=MUTED)
        c.text(XC + 2 * S, y0c - 78, r"$[\mathrm{head}_1;\ \mathrm{head}_2]$", fs=24, color=INK)
        c.text(XC + 2 * S, y0c + 5 * S + 30, r"$n \times d$", fs=20, color=MUTED)
    if k >= 4:
        y0c = YXC - 2.5 * S
        Sw = 40
        c.text(XWO - 36, YXC, r"$\times$", fs=30, color=DARK)
        cells(c, XWO, YXC - 2 * Sw, WO, Sw, lambda i, j, v: tint(C_A, .12 + .6 * abs(v)), ec="white", lw=2, numbers=False)
        outline(c, XWO, YXC - 2 * Sw, 4, 4, Sw, color=C_A, lw=2.6)
        c.text(XWO + 2 * Sw, YXC - 2 * Sw - 30, r"$W^O$", fs=26, color=C_A)
        c.text(XWO + 2 * Sw, YXC + 2 * Sw + 30, r"$d \times d$", fs=20, color=MUTED)
        c.text(XOUT - 34, YXC, r"$=$", fs=30, color=DARK)
        cells(c, XOUT, y0c, OUTM, S, GREYS, numbers=False)
        mat_label(c, XOUT, 4 * S, y0c, r"$\mathrm{MHA}(X)$", r"$n \times d$")
    return c


def weights_figure():
    """The two heads' weights with their numbers: same X, two patterns (queries are rows, keys along the top)."""
    Sb = 98
    c = Canvas(2260, 940)
    for h, x0 in enumerate((330, 1420)):
        y0 = 300
        cells(c, x0, y0, A[h], Sb, lambda i, j, v: tint(C_A, .06 + .9 * v), fs=21,
              color=lambda i, j, v: "white" if v > .5 else INK, ec="white", lw=3)
        for i, w in enumerate(SENT):
            c.text(x0 - 18, y0 + (i + .5) * Sb, tok(w), fs=23, ha="right")
            c.ax.text(x0 + (i + .5) * Sb - 8, y0 - 14, tok(w), fontsize=22, ha="left", va="bottom", rotation=50,
                      rotation_mode="anchor", color=MUTED, zorder=7)
        c.text(x0 + 2.5 * Sb, 60, rf"$\mathbf{{head\ {h + 1}}}$" + r"$\ \ $" + W(NAMES[h]), fs=28, color=C_A)
        c.text(x0 + 2.5 * Sb, y0 + 5 * Sb + 45, rf"$A_{h + 1}$" + r"$\ \ n \times n = 5 \times 5$" + W(", rows sum to 1"),
               fs=22, color=MUTED)
    return c


if __name__ == "__main__":
    weights_figure().save("d2-s6-multi-head-weights", OUT)
    name = "d2-s6-multi-head"
    frames, durs = [], []
    for k in range(5):
        frames.append(snap(draw(k), f"{name}-{k + 1}"))
        durs.append(2600 if k < 4 else 5000)
    draw(4).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    print("A1\n", A[0], "\nA2\n", A[1], "\nout\n", OUTM)
