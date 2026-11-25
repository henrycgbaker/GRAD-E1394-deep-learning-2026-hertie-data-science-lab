"""d2-s7-mlp-per-token: the block's feed-forward network (FFN, also called the MLP) is one small network applied to every token's row on its own.
Toy model (d2_s6_common.py): X = E[ids] for "the court overturned the ban", n x d = 5 x 4.
MLP(x) = GELU(x W1) W2 with W1 (d x 4d = 4 x 16) and W2 (4d x d = 16 x 4): fixed-seed normal values (sd 0.5),
rounded to 1 decimal; biases left out so that everything drawn is everything computed; exact GELU (erf).
Weights and the 16-wide hidden rows are shown as tints (too many numbers to read), X and the output with numbers.
The hidden rows use the same cell size as X, so n x 4d is visibly wider; only 8 of its 16 columns are drawn,
with a break (and W1, W2 the same way). No title or sentence in the figure: the slide carries the words.
  -1  one row ("court"): 1 x 4 -> 1 x 16 -> 1 x 4; the other rows wait (ghosted)
  -2  every row through the same W1, W2 (drawn once): five lanes, and no lane crosses another
d2-s7-mlp-per-token-alt: the contrast as a picture: attention (left) draws a line from every row to every row,
  weighted by real weights (head 1 of d2-s6-multi-head, thickness and tint = weight); the MLP (right) has five
  parallel lanes through one shared network.
Colours (S6 grammar): MLP sage, attention plum, data grey; the GELU label red (the activation, as on Day 1).
C3 style (c3_style.block) for the main build: square cells, data grey with light shading, W1 and W2 in the FFN colour,
broken matrices drawn as two C3 pieces; the worked row keeps its numbers; dimensions symbolic only."""
import sys
from math import erf, sqrt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, ACT, C_MLP, C_ATT, tint, W, T, arr, line, cells,
                          outline, snap, write_gif, softmax, rows1, r2, num, rbox, E_TOY, IDS, SENT, X0_TOY)
from c3_style import block
from c3_2b import GLOW_PRODUCTS, SUF, LIFT, pglow, ncol

X = E_TOY[IDS]
rng = np.random.default_rng(11)
W1 = np.round(rng.normal(0, .5, (4, 16)), 1) + 0.0
W2 = np.round(rng.normal(0, .5, (16, 4)), 1) + 0.0
gelu = np.vectorize(lambda z: 0.5 * z * (1 + erf(z / sqrt(2))))
HID = gelu(X @ W1)
Y = r2(HID @ W2)
ROW = 1

CW, CH = 3150, 960
R = 116                                  # row height of X, the hidden rows and the output
SX, SY_ = 116, 116                       # column widths: X (and the hidden rows: same cells), output
G = 34                                   # weight cell
SHOW = [0, 1, 2, 3, 4, 5, 14, 15]        # the 4d = 16 hidden columns drawn: the first six, a break, the last two
BRK = 46                                 # width of the break
Y0 = 170
XX = 290
XW1 = XX + 4 * SX + 100
XH = XW1 + 8 * G + BRK + 110
XW2 = XH + 8 * SX + BRK + 110
XY = XW2 + 4 * G + 110
GH = "#f3f3f3"


def tok(w):
    return rf"$\mathit{{{w}}}$"


def wtint(v, vmax=1.2):
    return tint(C_MLP, .12 + .75 * min(1, abs(v) / vmax))


def htint(v, vmax=1.0):
    return tint("#4a4a4a", .08 + .6 * min(1, abs(v) / vmax))


def xpos(x0, j, w):
    """x of drawn column j (0..7) with the break after the sixth."""
    return x0 + j * w + (BRK if j >= 6 else 0)


def brk(c, xb, ytop, h):
    """The break: a white gap with slanted ticks top and bottom and a centred ellipsis."""
    for y in (ytop, ytop + h):
        for dx in (-7, 7):
            c.ax.plot([xb + dx - 9, xb + dx + 9], [y + 14, y - 14], color="#6a6a6a", lw=2.2, zorder=9)
    c.text(xb, ytop + h / 2, r"$\cdots$", fs=28, color="#6a6a6a", z=9)


def wide(c, x0, y0, vals, w, rows, weight=None, on=None):
    """A matrix with 16 columns drawn as SHOW (two C3 pieces) with a break; vals rows x 16.
    on: the one row drawn (the others are dashed placeholders), or None for all rows."""
    m = float(np.abs(vals).max())
    for cols, xs in ((SHOW[:6], x0), (SHOW[6:], x0 + 6 * w + BRK)):
        sub = vals[:rows][:, cols]
        if on is None:
            block(c, xs, y0, sub, weight=weight, S=w, scale=m)
        else:
            block(c, xs, y0, sub, S=w, show=False)
            block(c, xs, y0 + on * w, sub[on:on + 1], weight=weight, S=w, scale=m, z=4)
    brk(c, x0 + 6 * w + BRK / 2, y0, rows * w)


def tall(c, x0, y0, vals, w, weight):
    """W2 (16 x 4) drawn as SHOW rows (two C3 pieces) with a break."""
    m = float(np.abs(vals).max())
    block(c, x0, y0, vals[SHOW[:6]], weight=weight, S=w, scale=m)
    block(c, x0, y0 + 6 * w + BRK, vals[SHOW[6:]], weight=weight, S=w, scale=m)
    yb = y0 + 6 * w + BRK / 2
    for x in (x0, x0 + 4 * w):
        for dy in (-7, 7):
            c.ax.plot([x - 14, x + 14], [yb + dy + 9, yb + dy - 9], color="#6a6a6a", lw=2.2, zorder=9)
    c.text(x0 + 2 * w, yb, r"$\vdots$", fs=26, color="#6a6a6a", z=9)


def c3data(c, x0, y0, vals, S, dec, row=None, fs=24):
    """A C3 data block with its numbers; row: draw only that row (the rest dashed placeholders)."""
    if row is None:
        block(c, x0, y0, vals, S=S)
        rows = range(vals.shape[0])
    else:
        block(c, x0, y0, vals, S=S, show=False)
        block(c, x0, y0 + row * S, vals[row:row + 1], S=S, scale=float(np.abs(vals).max()), z=4)
        rows = [row]
    for i in rows:
        for j in range(vals.shape[1]):
            c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, num(vals[i, j], dec), fs=fs, z=9)


def draw(k):
    """k = 1 one row; 2 every row. No title or sentence in the figure: the slide carries them."""
    c = Canvas(CW, CH)
    on = ROW if k == 1 else None
    yc = Y0 + 2.5 * R
    c3data(c, XX, Y0, X, SX, 1, row=on)
    for i, w in enumerate(SENT):
        c.text(XX - 16, Y0 + (i + .5) * R, tok(w), fs=26, ha="right", color=INK if (k == 2 or i == ROW) else "#b0b0b0")
    c.text(XX + 2 * SX, Y0 - 45, r"$X$", fs=32)
    c.text(XX + 2 * SX, Y0 + 5 * R + 40, r"$n \times d$", fs=26, color=MUTED)
    # x W1 (d x 4d)
    c.text(XW1 - 52, yc, r"$\times$", fs=32, color=DARK)
    yw1 = yc - 2 * G
    wide(c, XW1, yw1, W1, G, 4, weight=C_MLP)
    wmid = XW1 + (8 * G + BRK) / 2
    c.text(wmid, yw1 - 52, r"$W_1$", fs=32, color=C_MLP)
    c.text(wmid, yw1 + 4 * G + 38, r"$d \times 4d$", fs=26, color=MUTED)
    # = GELU(X W1), n x 4d, same cells as X
    c.text(XH - 55, yc, r"$=$", fs=32, color=DARK)
    gy, gh = (Y0, 5 * R) if on is None else (Y0 + on * R, R)           # 2b: the hidden rows come from X W1
    pglow(c, XH, gy, 6 * SX, gh, C_MLP, z=3)
    pglow(c, XH + 6 * SX + BRK, gy, 2 * SX, gh, C_MLP, z=3)
    wide(c, XH, Y0, HID, SX, 5, on=on)
    hmid = XH + (8 * SX + BRK) / 2
    c.text(hmid - 4, Y0 - 45 - LIFT, r"$\mathrm{GELU}$", fs=30, color=ACT, ha="right")
    c.text(hmid - 4, Y0 - 45 - LIFT, r"$(XW_1)$", fs=30, ha="left", color=ncol(C_MLP, INK))
    c.text(hmid, Y0 + 5 * R + 40, r"$n \times 4d$", fs=26, color=MUTED)
    # x W2 (4d x d)
    c.text(XW2 - 52, yc, r"$\times$", fs=32, color=DARK)
    yw2 = yc - (8 * G + BRK) / 2
    tall(c, XW2, yw2, W2, G, C_MLP)
    c.text(XW2 + 2 * G, yw2 - 40, r"$W_2$", fs=32, color=C_MLP)
    c.text(XW2 + 2 * G, yw2 + 8 * G + BRK + 38, r"$4d \times d$", fs=26, color=MUTED)
    # = FFN(X)
    c.text(XY - 55, yc, r"$=$", fs=32, color=DARK)
    pglow(c, XY, gy, 4 * SY_, gh, C_MLP, z=3)                     # 2b: FFN(X) = hidden W2
    c3data(c, XY, Y0, Y, SY_, 2, row=on, fs=22)
    c.text(XY + 2 * SY_, Y0 - 45 - LIFT, r"$\mathrm{FFN}(X)$", fs=32, color=ncol(C_MLP, INK))
    c.text(XY + 2 * SY_, Y0 + 5 * R + 40, r"$n \times d$", fs=26, color=MUTED)
    rows = [ROW] if k == 1 else range(5)
    for i in rows:                                       # the row being worked on, outlined in each matrix
        for x0, w in ((XX, 4 * SX), (XH, 8 * SX + BRK), (XY, 4 * SY_)):
            outline(c, x0, Y0 + i * R, 1, 1, w, color=INK if k == 1 else "#5a5a5a", lw=4 if k == 1 else 2.6, z=8, Sy=R)
    if k == 1:
        c.text(XX + 2 * SX, Y0 + 5 * R + 95, r"$1 \times d$", fs=26, color=DARK)
        c.text(hmid, Y0 + 5 * R + 95, r"$1 \times 4d$", fs=26, color=DARK)
        c.text(XY + 2 * SY_, Y0 + 5 * R + 95, r"$1 \times d$", fs=26, color=DARK)
    return c


def draw_alt():
    """Attention mixes rows; the MLP keeps them in lanes."""
    Wq = np.array([[0.1, 1.9], [2.5, -1.8], [1.2, 2.7], [0.1, -2.2]])      # head 1 of d2-s6-multi-head
    Wk = np.array([[-0.4, 2.4], [0.9, 0.4], [-1.8, 2.9], [1.9, 2.2]])
    A = rows1(softmax((X0_TOY @ Wq) @ (X0_TOY @ Wk).T / np.sqrt(2)))
    c = Canvas(2400, 1060)
    ys = [300 + 130 * i for i in range(5)]
    panels = [(280, 1020, W("attention"), C_ATT),
              (1500, 2240, W("FFN: each row on its own"), C_MLP)]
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
        else:
            xm = (xa + xb) / 2
            rbox(c, xm, (ys[0] + ys[-1]) / 2, 230, ys[-1] - ys[0] + 110, ec=col, fc=tint(col, .1), lw=4, r=18, z=3)
            for i in range(5):
                arr(c, (xa + 120, ys[i]), (xb - 120, ys[i]), color=tint(col, .9), lw=5, head=26, z=5)
            c.text(xm, ys[0] - 118, r"$W_1,\ W_2$", fs=28, color=col)
        c.text(xa + 60, ys[0] - 70, W("in"), fs=24, color=MUTED)
        c.text(xb - 60, ys[0] - 70, W("out"), fs=24, color=MUTED)
    return c


if __name__ == "__main__":
    name = "d2-s7-mlp-per-token" + SUF
    frames = [snap(draw(1), f"{name}-1"), snap(draw(2), f"{name}-2")]
    draw(2).save(name, OUT)
    write_gif(frames, [3200, 5000], f"{name}.gif")
    draw_alt().save(f"{name}-alt", OUT)
    print("MLP(X)\n", Y)
