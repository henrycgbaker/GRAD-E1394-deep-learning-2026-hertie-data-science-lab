"""d2-s6-multi-head: multi-head attention with h = 2 heads on "the court overturned the ban", built in frames.
Toy model: X is the S6 input X0_TOY (d2_s6_common.py, 5 x 4) widened to d = 8 with four more fixed columns (seed 7,
1 decimal), so that each head is d/h = 4 wide (not 2: a 2-wide vector looks deliberate, not generic).
Each head has its own W^Q_i, W^K_i, W^V_i (d x d/h = 8 x 4), its own weights A_i = softmax(Q_i K_i^T / sqrt(4)) (5 x 5)
and its own output head_i = A_i V_i (5 x 4). The concatenation [head_1; head_2] is n x h*d_v = 5 x 8; W^O
(h*d_v x d = 8 x 8) maps it back to n x d, the shape of X. (With the usual d_v = d/h, h*d_v = d.)
W^Q_i, W^K_i were fitted once (numpy gradient descent on a cross-entropy to a target pattern, seed 7), rounded to
1 decimal and written below: head 1 links subject and verb ("who did it?": the -> court, court <-> overturned),
head 2 verb and object ("to what?": overturned <-> ban, the -> ban). Every number shown is computed here.
No title in the figure: the slide carries the words.
Frames -1..-5: X | + head 1 | + head 2 | concatenate | x W^O = MHA(X).
Colours: W^Q blue, W^K ochre, W^V and V teal, weights A and W^O plum (attention), data grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, C_Q, C_K, C_V, C_A, tint, W, arr, line, cells, rows1,
                          outline, snap, write_gif, softmax, r2, SENT, X0_TOY)

_rng = np.random.default_rng(7)
_extra = np.round(_rng.normal(0, .5, (5, 4)), 1)
_extra[3] = _extra[0] + np.array([0.1, -0.1, 0.1, 0.0])
X = np.hstack([X0_TOY, _extra])
D, H, DH = 8, 2, 4
WQ = [np.array([[-1.3, -0.1, 0.6, -0.4], [0.0, 0.2, -1.3, -0.6], [0.9, -0.7, -1.2, 0.9], [-0.5, -0.8, -0.2, 0.4],
                [0.1, -0.2, -0.1, 0.2], [0.3, -0.1, -0.1, 0.2], [0.3, -0.4, -0.6, 0.4], [-0.6, 0.6, 0.4, -0.8]]),
      np.array([[-0.5, 0.2, 1.0, -0.1], [1.4, 0.1, 0.9, 0.2], [-0.7, 1.2, -0.5, 0.8], [0.1, 0.8, -0.2, -0.4],
                [0.4, 0.6, 0.7, 0.7], [0.8, 0.3, 0.1, 0.2], [-0.6, 1.0, 0.8, 1.3], [-1.5, -0.9, 0.3, -0.1]])]
WK = [np.array([[0.4, -0.5, -1.4, 0.3], [0.0, 0.0, -0.2, -0.1], [-1.4, 0.4, 1.3, -0.8], [-0.3, -0.8, 0.0, 0.6],
                [0.5, 0.4, -0.4, -0.3], [0.5, 0.2, 0.1, 0.1], [-0.5, 0.7, -0.1, -0.9], [-0.6, -0.2, -0.5, -0.3]]),
      np.array([[-0.7, -0.8, 0.8, -0.3], [1.2, 0.5, 0.1, -0.7], [-0.5, -0.2, -1.4, -0.6], [-1.2, 0.6, 0.1, 0.3],
                [0.8, -0.6, 0.3, -0.2], [0.8, 0.2, 0.2, 0.3], [0.4, -1.3, -0.6, -1.1], [-0.8, -0.9, -0.2, -0.8]])]
_rv = np.random.default_rng(3)
WV = [np.round(_rv.normal(0, .5, (D, DH)), 1) + 0.0 for _ in range(H)]
WO = np.round(_rv.normal(0, .4, (D, D)), 1) + 0.0
A = [rows1(softmax((X @ WQ[i]) @ (X @ WK[i]).T / np.sqrt(DH))) for i in range(H)]
V = [r2(X @ WV[i]) for i in range(H)]
HD = [r2(A[i] @ V[i]) for i in range(H)]
CAT = np.hstack(HD)
OUTM = r2(CAT @ WO)
NAMES = ["who did it?", "to what?"]      # used in the slide text and the handout caption, not in the figure

S = 38
g = 20                                   # weight-glyph cell
CW, CH = 3330, 1200
XX, YXC = 270, 640                       # X: left edge, vertical centre
YH = [330, 950]                          # head rows: vertical centres
XG = XX + D * S + 120                    # W glyphs
GW = DH * g                              # one glyph's width
XA = XG + 3 * GW + 2 * 40 + 300          # A
XV_ = XA + 5 * S + 100                   # V
XHD = XV_ + DH * S + 100                 # head
XC = XHD + DH * S + 190                  # concatenation
XWO = XC + D * S + 90
SW = 28
XOUT = XWO + D * SW + 90
GREYS = lambda i, j, v: "#%02x%02x%02x" % ((int(235 - 70 * min(1, abs(v) / 1.6)),) * 3)   # noqa: E731


def tok(w):
    return rf"$\mathit{{{w}}}$"


def mat_label(c, x, w, ytop, name, shape, col=INK, rows=5):
    c.text(x + w / 2, ytop - 30, name, fs=26, color=col)
    c.text(x + w / 2, ytop + rows * S + 30, shape, fs=20, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    y0 = YXC - 2.5 * S
    cells(c, XX, y0, X, S, GREYS, numbers=False)
    for i, w in enumerate(SENT):
        c.text(XX - 16, y0 + (i + .5) * S, tok(w), fs=21, ha="right")
    mat_label(c, XX, D * S, y0, r"$X$", r"$n \times d = 5 \times 8$")

    for h in range(H):
        if k < h + 1:
            continue
        yc = YH[h]
        ytop = yc - 2.5 * S
        arr(c, (XX + D * S + 12, YXC + (-40 if h == 0 else 40)), (XG - 16, yc), color="#7a7a7a", lw=3, head=22)
        for m, (Wm, col, nm) in enumerate(((WQ[h], C_Q, "Q"), (WK[h], C_K, "K"), (WV[h], C_V, "V"))):
            gx = XG + m * (GW + 40)
            cells(c, gx, yc - D / 2 * g, Wm, g, lambda i, j, v, col=col: tint(col, .15 + .7 * min(1, abs(v) / 1.5)),
                  ec="white", lw=1, numbers=False)
            outline(c, gx, yc - D / 2 * g, D, DH, g, color=col, lw=2.4)
            c.text(gx + GW / 2, yc - D / 2 * g - 34, rf"$W^{nm}_{h + 1}$", fs=22, color=col)
        xm = XG + 1.5 * GW + 40
        c.text(xm, yc + D / 2 * g + 30, r"$d \times d/h$", fs=19, color=MUTED)
        c.text(xm, yc + D / 2 * g + 62, r"$8 \times 4$", fs=19, color=MUTED)
        c.text(XG - 20, yc - D / 2 * g - 90, rf"$\mathbf{{head\ {h + 1}}}$", fs=26, ha="left", color=C_A)
        arr(c, (XG + 3 * GW + 2 * 40 + 14, yc), (XA - 200, yc), color="#7a7a7a", lw=3, head=22)
        cells(c, XA, ytop, A[h], S, lambda i, j, v: tint(C_A, .06 + .9 * v), ec="white", lw=2.5, numbers=False)
        for i, w in enumerate(SENT):
            c.text(XA - 14, ytop + (i + .5) * S, tok(w), fs=19, ha="right")
            c.ax.text(XA + (i + .5) * S - 6, ytop - 10, tok(w), fontsize=18, ha="left", va="bottom", rotation=55,
                      rotation_mode="anchor", color=MUTED, zorder=7)
        c.text(XA + 2.5 * S, ytop + 5 * S + 30, rf"$A_{h + 1}\ \ n \times n$", fs=20, color=C_A)
        c.text(XV_ - 40, yc, r"$\times$", fs=28, color=DARK)
        cells(c, XV_, ytop, V[h], S, lambda i, j, v: tint(C_V, .12 + .6 * min(1, abs(v) / 1.2)), numbers=False)
        mat_label(c, XV_, DH * S, ytop, rf"$V_{h + 1}$", r"$n \times d/h$", col=C_V)
        c.text(XHD - 44, yc, r"$=$", fs=30, color=DARK)
        cells(c, XHD, ytop, HD[h], S, GREYS, numbers=False)
        mat_label(c, XHD, DH * S, ytop, rf"$\mathrm{{head}}_{h + 1}$", r"$n \times d/h = 5 \times 4$")

    if k >= 3:
        for h in range(H):
            arr(c, (XHD + DH * S + 14, YH[h] + (30 if h == 0 else -30)), (XC - 14, y0 + (1 if h == 0 else 4) * S),
                color="#7a7a7a", lw=3, head=22)
        cells(c, XC, y0, CAT, S, GREYS, numbers=False)
        line(c, (XC + DH * S, y0 - 8), (XC + DH * S, y0 + 5 * S + 8), color=INK, lw=3.5, z=8)
        c.text(XC + DH / 2 * S, y0 - 26, r"$1$", fs=21, color=MUTED)
        c.text(XC + 1.5 * DH * S, y0 - 26, r"$2$", fs=21, color=MUTED)
        c.text(XC + DH * S, y0 - 76, r"$[\mathrm{head}_1;\ \mathrm{head}_2]$", fs=24, color=INK)
        c.text(XC + DH * S, y0 + 5 * S + 40, r"$n \times h\,d_v$", fs=20, color=MUTED)
        c.text(XC + DH * S, y0 + 5 * S + 72, r"$= 5 \times (4 + 4)$", fs=20, color=MUTED)
    if k >= 4:
        c.text(XWO - 44, YXC, r"$\times$", fs=30, color=DARK)
        yw = YXC - D / 2 * SW
        cells(c, XWO, yw, WO, SW, lambda i, j, v: tint(C_A, .12 + .6 * min(1, abs(v) / .8)), ec="white", lw=1.6,
              numbers=False)
        outline(c, XWO, yw, D, D, SW, color=C_A, lw=2.6)
        c.text(XWO + D / 2 * SW, yw - 30, r"$W^O$", fs=26, color=C_A)
        c.text(XWO + D / 2 * SW, yw + D * SW + 30, r"$h\,d_v \times d$", fs=20, color=MUTED)
        c.text(XOUT - 44, YXC, r"$=$", fs=30, color=DARK)
        cells(c, XOUT, y0, OUTM, S, GREYS, numbers=False)
        mat_label(c, XOUT, D * S, y0, r"$\mathrm{MHA}(X)$", r"$n \times d = 5 \times 8$")
    return c


def weights_figure():
    """The two heads' weights with their numbers: same X, two patterns (queries are rows, keys along the top)."""
    Sb = 98
    c = Canvas(2060, 820)
    for h, x0 in enumerate((330, 1290)):
        y0 = 230
        cells(c, x0, y0, A[h], Sb, lambda i, j, v: tint(C_A, .06 + .9 * v), fs=21,
              color=lambda i, j, v: "white" if v > .5 else INK, ec="white", lw=3)
        for i, w in enumerate(SENT):
            c.text(x0 - 18, y0 + (i + .5) * Sb, tok(w), fs=23, ha="right")
            c.ax.text(x0 + (i + .5) * Sb - 8, y0 - 14, tok(w), fontsize=22, ha="left", va="bottom", rotation=50,
                      rotation_mode="anchor", color=MUTED, zorder=7)
        c.text(x0 + 2.5 * Sb, y0 + 5 * Sb + 45, rf"$A_{h + 1}$" + r"$\ \ (\mathbf{head\ " + str(h + 1) + r"})\ \ n \times n$",
               fs=22, color=C_A)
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
    print("A1\n", A[0].round(2), "\nA2\n", A[1].round(2))
