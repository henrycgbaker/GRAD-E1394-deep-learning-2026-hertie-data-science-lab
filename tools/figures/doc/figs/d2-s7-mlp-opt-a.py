"""d2-s7-mlp-opt-a: option A of audit item 4 - d2-s7-mlp-per-token -1 and -2 exactly as before 2026-11-24
(eff15bc^), under their own names. Old colours: MLP sage.

d2-s7-mlp-per-token: the block's MLP is one small network applied to every token's row on its own.
Toy model (d2_s6_common.py): X = E[ids] for "the court overturned the ban", n x d = 5 x 4.
MLP(x) = GELU(x W1) W2 with W1 (d x 4d = 4 x 16) and W2 (4d x d = 16 x 4): fixed-seed normal values (sd 0.5),
rounded to 1 decimal; biases left out so that everything drawn is everything computed; exact GELU (erf).
Weights and the 16-wide hidden rows are shown as tints (too many numbers to read), X and the output with numbers.
  -1  one row ("court"): 1 x 4 -> 1 x 16 -> 1 x 4; the other rows wait (ghosted)
  -2  every row through the same W1, W2 (drawn once): five lanes, and no lane crosses another
d2-s7-mlp-per-token-alt: the contrast as a picture: attention (left) draws a line from every row to every row,
  weighted by real weights (head 1 of d2-s6-multi-head, thickness and tint = weight); the MLP (right) has five
  parallel lanes through one shared network.
Colours (S6 grammar): MLP sage, attention plum, data grey; the GELU label red (the activation, as on Day 1)."""
import sys
from math import erf, sqrt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, ACT, C_MLP, C_ATT, tint, W, T, arr, line, cells,
                          outline, snap, write_gif, softmax, rows1, r2, rbox, E_TOY, IDS, SENT, X0_TOY)
from d2_common import SAGE
C_MLP = SAGE            # the pre-2026-11-24 MLP colour

X = E_TOY[IDS]
rng = np.random.default_rng(11)
W1 = np.round(rng.normal(0, .5, (4, 16)), 1) + 0.0
W2 = np.round(rng.normal(0, .5, (16, 4)), 1) + 0.0
gelu = np.vectorize(lambda z: 0.5 * z * (1 + erf(z / sqrt(2))))
HID = gelu(X @ W1)
Y = r2(HID @ W2)
ROW = 1

CW, CH = 2440, 900
R = 80                                   # row height of X, H, Y
SX, SH, SY_ = 106, 20, 128               # column widths: X, hidden / W, output
Y0 = 300
XX = 300
XW1 = XX + 4 * SX + 95
XH = XW1 + 16 * SH + 100
XW2 = XH + 16 * SH + 110
XY = XW2 + 4 * SH + 100
GH = "#f3f3f3"


def tok(w):
    return rf"$\mathit{{{w}}}$"


def wtint(v, vmax=1.2):
    return tint(C_MLP, .12 + .75 * min(1, abs(v) / vmax))


def htint(v, vmax=1.0):
    return tint("#4a4a4a", .08 + .6 * min(1, abs(v) / vmax))


def draw(k):
    """k = 1 one row; 2 every row."""
    c = Canvas(CW, CH)
    caps = ["the MLP on one row: $d \\to 4d \\to d$, here $4 \\to 16 \\to 4$",
            "every row through the same $W_1, W_2$: no row reads another row"]
    c.text(CW / 2, 70, T(caps[k - 1]), fs=31)
    on = (lambda i, j: i == ROW) if k == 1 else None
    # X
    cells(c, XX, Y0, X, SX, DATA, dec=1, fs=25, Sy=R, ec="#8a8a8a", show=on)
    for i, w in enumerate(SENT):
        c.text(XX - 16, Y0 + (i + .5) * R, tok(w), fs=26, ha="right", color=INK if (k == 2 or i == ROW) else "#b0b0b0")
    c.text(XX + 2 * SX, Y0 - 45, r"$X$", fs=32)
    c.text(XX + 2 * SX, Y0 + 5 * R + 40, r"$n \times d$", fs=26, color=MUTED)
    # x W1
    c.text(XW1 - 48, Y0 + 2.5 * R, r"$\times$", fs=32, color=DARK)
    yw1 = Y0 + 2.5 * R - 2 * SH
    cells(c, XW1, yw1, W1, SH, lambda i, j, v: wtint(v), numbers=False, ec="white", lw=1)
    outline(c, XW1, yw1, 4, 16, SH, color=C_MLP, lw=3)
    c.text(XW1 + 8 * SH, yw1 - 40, r"$W_1$", fs=32, color=C_MLP)
    c.text(XW1 + 8 * SH, yw1 + 4 * SH + 38, r"$d \times 4d$", fs=26, color=MUTED)
    # = hidden, GELU
    c.text(XH - 50, Y0 + 2.5 * R, r"$=$", fs=32, color=DARK)
    cells(c, XH, Y0, HID, SH, lambda i, j, v: htint(v), numbers=False, Sy=R, ec="white", lw=1.2, show=on)
    c.text(XH + 8 * SH, Y0 - 45, r"$\mathrm{GELU}(XW_1)$", fs=30)
    c.text(XH + 8 * SH, Y0 + 5 * R + 40, r"$n \times 4d$", fs=26, color=MUTED)
    # x W2
    c.text(XW2 - 48, Y0 + 2.5 * R, r"$\times$", fs=32, color=DARK)
    yw2 = Y0 + 2.5 * R - 8 * SH
    cells(c, XW2, yw2, W2, SH, lambda i, j, v: wtint(v), numbers=False, ec="white", lw=1)
    outline(c, XW2, yw2, 16, 4, SH, color=C_MLP, lw=3)
    c.text(XW2 + 2 * SH, yw2 - 40, r"$W_2$", fs=32, color=C_MLP)
    c.text(XW2 + 2 * SH, yw2 + 16 * SH + 38, r"$4d \times d$", fs=26, color=MUTED)
    # = Y
    c.text(XY - 50, Y0 + 2.5 * R, r"$=$", fs=32, color=DARK)
    cells(c, XY, Y0, Y, SY_, DATA, fs=24, Sy=R, ec="#8a8a8a", show=on)
    c.text(XY + 2 * SY_, Y0 - 45, r"$\mathrm{MLP}(X)$", fs=32)
    c.text(XY + 2 * SY_, Y0 + 5 * R + 40, r"$n \times d$", fs=26, color=MUTED)
    rows = [ROW] if k == 1 else range(5)
    for i in rows:                                       # the row being worked on, outlined in each matrix
        for x0, w in ((XX, 4 * SX), (XH, 16 * SH), (XY, 4 * SY_)):
            outline(c, x0, Y0 + i * R, 1, 1, w, color=INK if k == 1 else "#5a5a5a", lw=4 if k == 1 else 2.6, z=8, Sy=R)
    if k == 1:
        c.text(XX + 2 * SX, Y0 + 5 * R + 100, r"$1 \times 4$", fs=26, color=DARK)
        c.text(XH + 8 * SH, Y0 + 5 * R + 100, r"$1 \times 16$", fs=26, color=DARK)
        c.text(XY + 2 * SY_, Y0 + 5 * R + 100, r"$1 \times 4$", fs=26, color=DARK)
    else:
        c.text(CW / 2, Y0 + 5 * R + 120, T("row $i$ out depends only on row $i$ in: the two rows for $\\mathit{the}$ come out the same"),
               fs=26, color=MUTED)
    return c


def draw_alt():
    """Attention mixes rows; the MLP keeps them in lanes."""
    Wq = np.array([[0.1, 1.9], [2.5, -1.8], [1.2, 2.7], [0.1, -2.2]])      # head 1 of d2-s6-multi-head
    Wk = np.array([[-0.4, 2.4], [0.9, 0.4], [-1.8, 2.9], [1.9, 2.2]])
    A = rows1(softmax((X0_TOY @ Wq) @ (X0_TOY @ Wk).T / np.sqrt(2)))
    c = Canvas(2400, 1060)
    ys = [300 + 130 * i for i in range(5)]
    panels = [(280, 1020, W("attention: every row reads every row"), C_ATT),
              (1500, 2240, W("MLP: each row on its own"), C_MLP)]
    for p, (xa, xb, title, col) in enumerate(panels):
        c.text((xa + xb) / 2, 160, title, fs=28, color=INK)
        for i, w in enumerate(SENT):
            c.text(xa - 20, ys[i], tok(w), fs=26, ha="right")
            c.ax.add_patch(Rectangle((xa, ys[i] - 26), 120, 52, fc=DATA, ec="#8a8a8a", lw=1.6, zorder=4))
            c.ax.add_patch(Rectangle((xb - 120, ys[i] - 26), 120, 52, fc=DATA, ec="#8a8a8a", lw=1.6, zorder=4))
        if p == 0:
            for i in range(5):                            # query row i (right) reads key row j (left)
                for j in range(5):
                    a = A[i, j]
                    if a < 0.02:
                        continue
                    c.ax.plot([xa + 120, xb - 120], [ys[j], ys[i]], color=tint(col, .25 + .75 * a), lw=1.2 + 9 * a,
                              zorder=2 + a, solid_capstyle="butt")
            c.text((xa + xb) / 2, ys[-1] + 110, W("line width = attention weight (head 1)"), fs=24, color=MUTED)
        else:
            xm = (xa + xb) / 2
            rbox(c, xm, (ys[0] + ys[-1]) / 2, 230, ys[-1] - ys[0] + 110, ec=col, fc=tint(col, .1), lw=4, r=18, z=3)
            for i in range(5):
                arr(c, (xa + 120, ys[i]), (xb - 120, ys[i]), color=tint(col, .9), lw=5, head=26, z=5)
            c.text(xm, ys[0] - 118, r"$W_1,\ W_2$", fs=28, color=col)
            c.text((xa + xb) / 2, ys[-1] + 110, W("no lane crosses another"), fs=24, color=MUTED)
        c.text(xa + 60, ys[0] - 70, W("in"), fs=24, color=MUTED)
        c.text(xb - 60, ys[0] - 70, W("out"), fs=24, color=MUTED)
    c.text(1200, 60, T("the only place rows exchange information is attention"), fs=31)
    return c


if __name__ == "__main__":
    snap(draw(1), "d2-s7-mlp-opt-a-1")
    snap(draw(2), "d2-s7-mlp-opt-a-2")
    print("d2-s7-mlp-opt-a 2 frames")
