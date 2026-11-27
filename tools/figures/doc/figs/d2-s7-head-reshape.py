"""d2-s7-head-reshape: multi-head attention in code is a reshape, not extra weights
(slide "Multi-head attention / In code: a reshape, not extra weights"). BERT-base sizes: d = 768, h = 12 heads,
d/h = 64; one text of n = 5 tokens ("the court overturned the ban"), batch b.
  -1  Q = X W^Q: one d x d matrix, as for a single head; Q is n x 768
  -2  q.view(b, n, 12, 64): each row is cut into 12 slices of 64 columns; slice k belongs to head k. W^Q is unchanged
  -3  .transpose(1, 2): (b, 12, n, 64), a pile of 12 small n x 64 matrices, one per head (heads act like a batch)
  -4  attention runs on every head at once (12 different n x n weight patterns), the outputs are put back side by
      side with .transpose(1, 2).reshape(b, n, 768), and W^O (768 x 768) mixes them
K and V are cut the same way (not drawn). The attention tints in frame 4 are illustrative (softmax of seeded normal
scores, one 5 x 5 pattern per head), not values; no numbers are shown.
Colours (S6 grammar): data grey, W^Q / Q blue, attention weights plum, W^O plum outline, outputs grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_Q, C_A, C_ATT, tint, W, T, arr, rbox, snap,
                          write_gif, softmax)

CW, CH = 2600, 1480
n, H = 5, 12
RH = 44                         # row height
Y1 = 230                        # top of row 1 (X, W^Q, Q)
XQ, SW = 880, 126               # Q's left edge, width of one 64-column slice
Y2 = 1010                       # top of row 2 (the pile of heads)
TOKS = ["the", "court", "overturned", "the", "ban"]
rng = np.random.default_rng(12)
PAT = softmax(rng.normal(0, 1.4, (H, n, n)))


def code(c, x, y, s, ha="center", color=DARK):
    c.ax.text(x, y, s, ha=ha, va="center", color=color, family="DejaVu Sans Mono", fontsize=24, zorder=8)


Q1_FC = "#a0a0a0"     # head 1's slice of Q, picked out (data: greyscale)


def slice_fc(k):
    # Q is data: greyscale (head 1 picked out darker), as the side-by-side heads in row 2
    return Q1_FC if k == 0 else (DATA if k % 2 else "#c8c8c8")


def matrix(c, x, y, w, rows, fc, ec="white"):
    for i in range(rows):
        c.ax.add_patch(Rectangle((x, y + i * RH), w, RH, fc=fc, ec=ec, lw=1.6, zorder=3))


def row1(c, k):
    # X
    xx, wx = 300, 190
    for i, t in enumerate(TOKS):
        c.text(xx - 14, Y1 + (i + .5) * RH, rf"$\mathit{{{t}}}$", fs=24, ha="right", color=MUTED)
    matrix(c, xx, Y1, wx, n, DATA)
    c.text(xx + wx / 2, Y1 - 45, r"$X$", fs=32)
    c.text(xx + wx / 2, Y1 + n * RH + 42, r"$n \times 768$", fs=25, color=MUTED)
    c.text(xx + wx + 42, Y1 + n * RH / 2, r"$\times$", fs=32, color=DARK)
    # W^Q
    xw, sw = xx + wx + 80, 220
    c.ax.add_patch(Rectangle((xw, Y1), sw, n * RH, fc=tint(C_Q, .3), ec=C_Q, lw=3.4, zorder=3))
    c.text(xw + sw / 2, Y1 + n * RH / 2, r"$W^Q$", fs=32)
    c.text(xw + sw / 2, Y1 + n * RH + 42, r"$768 \times 768$", fs=25, color=MUTED)
    c.text(xw + sw + 40, Y1 + n * RH / 2, r"$=$", fs=32, color=DARK)
    if k >= 2:
        c.text(xw + sw / 2, Y1 + n * RH + 92, W("unchanged"), fs=25, color=C_Q)
    # Q
    if k == 1:
        matrix(c, XQ, Y1, H * SW, n, DATA)
        c.text(XQ + H * SW / 2, Y1 + n * RH + 42, r"$n \times 768$", fs=25, color=MUTED)
    else:
        for h in range(H):
            matrix(c, XQ + h * SW, Y1, SW, n, slice_fc(h))
            c.ax.plot([XQ + h * SW] * 2, [Y1 - 6, Y1 + n * RH + 6], color="white", lw=6, zorder=4)
            c.text(XQ + (h + .5) * SW, Y1 - 30, rf"${h + 1}$", fs=25, color=INK if h == 0 else MUTED)
            c.text(XQ + (h + .5) * SW, Y1 + n * RH + 36, r"$64$", fs=23, color=MUTED)
        c.text(XQ - 10, Y1 - 30, W("head"), fs=25, ha="right", color=MUTED)
        code(c, XQ + H * SW / 2, Y1 + n * RH + 100, "q.view(b, n, 12, 64)")
    c.text(XQ + H * SW / 2, Y1 - 88, r"$Q$", fs=32)


def pile(c, x, y, w, fc_front, fc_back, label=None, dx=17, dy=-13, inner=None):
    """12 sheets, head 12 at the back, head 1 in front."""
    for h in range(H - 1, -1, -1):
        xs, ys = x + h * dx, y + h * dy
        c.ax.add_patch(Rectangle((xs, ys), w, n * RH, fc=fc_front if h == 0 else fc_back, ec="#7a7a7a" if h == 0 else
                                 "#b0b0b0", lw=2 if h == 0 else 1.4, zorder=20 - h))
        if inner is not None and h == 0:
            inner(xs, ys)
    return x + (H - 1) * dx + w


def row2(c, k):
    xp = 200
    x_end = pile(c, xp, Y2, SW, Q1_FC, DATA,
                 inner=lambda xs, ys: [c.ax.plot([xs, xs + SW], [ys + i * RH] * 2, color="white", lw=1.6, zorder=21)
                                       for i in range(1, n)])
    xc = (xp + x_end) / 2
    c.text(xp + SW / 2, Y2 + n * RH + 42, r"$Q_1$" + W(" of head 1"), fs=25, color=INK)
    c.text(xc, Y2 - 265, W("one") + r"$\ n \times 64\ $" + W("per head"), fs=26)
    code(c, xc, Y2 - 212, ".transpose(1, 2)")
    arr(c, (XQ + 40, Y1 + n * RH + 135), (xc + 20, Y2 - 310), color="#7a7a7a", lw=3, head=22, rad=-.12)
    if k < 4:
        return
    # attention per head: 12 n x n patterns
    s_, dx, dy = 36, 17, -13
    wa = (H - 1) * dx + n * s_
    xa = 1000 - wa / 2
    arr(c, (x_end + 40, Y2 + n * RH / 2), (xa - 40, Y2 + n * RH / 2), color="#6a6a6a", lw=3.4, head=24)
    for h in range(H - 1, -1, -1):
        xs, ys = xa + h * dx, Y2 + (n * RH - n * s_) / 2 + h * dy
        for i in range(n):
            for j in range(n):
                c.ax.add_patch(Rectangle((xs + j * s_, ys + i * s_), s_, s_, fc=tint(C_A, .08 + .85 * PAT[h, i, j]),
                                         ec="white", lw=1.2, zorder=40 - h))
    xa_end = xa + wa
    c.text(1000, Y2 - 272, W("all heads at once"), fs=26)
    c.text(1000, Y2 - 198, r"$\mathrm{softmax}(Q_h K_h^\top / \sqrt{64})\, V_h$", fs=25, color=C_ATT)
    c.text(xa + n * s_ / 2, Y2 + n * RH + 42, r"$n \times n$" + W(" each"), fs=25, color=MUTED)
    # outputs back side by side, then W^O
    so = 56
    xo = 1790 - H * so / 2
    arr(c, (xa_end + 40, Y2 + n * RH / 2), (xo - 40, Y2 + n * RH / 2), color="#6a6a6a", lw=3.4, head=24)
    for h in range(H):
        matrix(c, xo + h * so, Y2, so, n, "#b5b5b5" if h == 0 else (DATA if h % 2 else "#c8c8c8"))
        c.ax.plot([xo + h * so] * 2, [Y2 - 4, Y2 + n * RH + 4], color="white", lw=5, zorder=4)
    xo_end = xo + H * so
    c.text(1790, Y2 - 265, W("side by side again"), fs=26)
    code(c, 1790, Y2 - 212, ".transpose(1, 2)")
    code(c, 1790, Y2 - 165, ".reshape(b, n, 768)")
    c.text(1790, Y2 + n * RH + 42, r"$n \times 768$", fs=25, color=MUTED)
    c.text(xo_end + 45, Y2 + n * RH / 2, r"$\times$", fs=32, color=DARK)
    rbox(c, xo_end + 160, Y2 + n * RH / 2, 140, n * RH, r"$W^O$", ec=C_ATT, fc=tint(C_ATT, .18), lw=3.4, fs=30, r=6)
    c.text(xo_end + 160, Y2 + n * RH + 42, r"$768 \times 768$", fs=25, color=MUTED)


CAPS = ["one projection, as for a single head: $Q = XW^Q$",
        "cut each row into 12 slices of 64: one slice per head",
        "move the head axis forward: 12 small matrices, like a batch",
        "attend in every head at once, put the slices back, mix with $W^O$"]


def draw(k):
    c = Canvas(CW, CH)
    # no title: the slide carries CAPS[k - 1] as its text (kept here for the record)
    row1(c, k)
    if k >= 3:
        row2(c, k)
    return c


if __name__ == "__main__":
    name = "d2-s7-head-reshape"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2, 3, 4)]
    write_gif(frames, [2600, 2800, 2800, 5000], f"{name}.gif")
    draw(4).save(name, OUT)
