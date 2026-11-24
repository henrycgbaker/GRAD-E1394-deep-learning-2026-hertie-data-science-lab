"""d2-s5-sequence-rows: what makes a sequence different, one idea per figure (splits d2-s5-sequence-different).
All four on one canvas size, so they replace each other in place on the slide.
  -table   a table of observations, and the same table with its rows shuffled: the same data, nothing lost
  -length  any length: a sentence of T = 5 tokens and one of T = 50
  -order   X = E[ids] for 'the court overturned the ban' (T x d, d = 10, rows labelled by token), and the same rows
           reordered: 'the ban overturned the court' -- the rows carry the order, so reordering them changes meaning
  -far     far-apart dependencies: 'it' at position 45 refers back to 'ban' at position 5
Companions, for the right-hand side of the same slide (the other view of the same idea):
  -order-tokens  the sentence as tokens, and the same tokens reordered: 'court' and 'ban' swap, meaning changes
  -length-X      the two sequences as matrices: X^(1), T_1 x d, and X^(2), T_2 x d (cut in the middle: same d,
                 many more rows)
  -far-X         the same dependency inside X: row 45 ('it') reaches back to row 5 ('ban')
No titles or sentences inside the figures: those are slide text. Tokens grey (data), the moved rows outlined."""
import os
import sys
import importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from s34_common import Canvas, rect, tint, OCHRE, MUTED, OUT

spec = importlib.util.spec_from_file_location("seqdiff", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "d2-s5-sequence-different.py"))
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)
T, B, INK = sd.T, sd.B, sd.INK
NAME = "d2-s5-sequence-rows"
CW, CH = 2400, 660
D = 10
rng = np.random.default_rng(5)
EMB = {w: rng.uniform(-1, 1, D) for w in ("the", "court", "overturned", "ban")}

ROWS = [["34", "52{,}000", "Mitte", "3"], ["61", "38{,}500", "Pankow", "1"], ["27", "44{,}000", "Neukölln", "2"],
        ["45", "71{,}000", "Spandau", "4"], ["52", "29{,}000", "Mitte", "2"]]
COLS = ["age", "income", "district", "household"]
PERM = [3, 0, 4, 2, 1]


def table(c, x0, y0, order, moved=False):
    tw, th = 215, 64
    for k, col in enumerate(COLS):
        rect(c, x0 + k * tw, y0, tw, th, fc=tint(OCHRE, 0.18), lw=2)
        c.text(x0 + k * tw + tw / 2, y0 + th / 2, T(col), fs=20)
    for r, i in enumerate(order):
        for k in range(4):
            rect(c, x0 + k * tw, y0 + (r + 1) * th, tw, th, fc="white", lw=2)
            c.text(x0 + k * tw + tw / 2, y0 + (r + 1.5) * th, T(ROWS[i][k]), fs=21)
    return x0 + 4 * tw, y0 + 6 * th


def draw_table():
    c = Canvas(CW, CH)
    xe, ye = table(c, 80, 130, range(5))
    table(c, 1460, 130, PERM)
    c.text((xe + 1460) / 2, 130 + 3.5 * 64, r"$=$", fs=60)
    return c


def mat(c, x0, y0, words, s=62, hot=()):
    for r, w in enumerate(words):
        c.text(x0 - 24, y0 + (r + .5) * s, rf"$\mathit{{{w}}}$", fs=22, ha="right")
        for j, v in enumerate(EMB[w]):
            g = 0.88 - 0.55 * abs(v)
            c.ax.add_patch(Rectangle((x0 + j * s, y0 + r * s), s, s, fc=(g, g, g), ec="#8a8a8a", lw=1.4, zorder=2))
        if r in hot:
            c.ax.add_patch(Rectangle((x0, y0 + r * s), D * s, s, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x0 + D * s / 2, y0 - 46, r"$\mathbf{X} = E[\mathrm{ids}]$", fs=26)
    return x0 + D * s


def draw_order():
    c = Canvas(CW, CH)
    sent = ["the", "court", "overturned", "the", "ban"]
    swap = ["the", "ban", "overturned", "the", "court"]
    y0 = 170
    xe = mat(c, 330, y0, sent, hot=(1, 4))
    mat(c, 1470, y0, swap, hot=(1, 4))
    c.text((xe + 1470 - 160) / 2 + 40, y0 + 2.5 * 62, r"$\neq$", fs=60)
    for x in (330, 1470):
        c.text(x + D * 62 / 2, y0 + 5 * 62 + 46, r"$T \times d$", fs=22, color=MUTED)
    return c


def draw_length():
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    y = 250
    _, xe = sd.token_boxes(c, 200, y, ["the", "court", "overturned", "the", "ban"])
    c.text(xe + 30, y, r"$T = 5$", fs=24, ha="left")
    xe = sd.blanks(c, 200, y + 150, 50, 30, 6)
    c.text(xe + 30, y + 150, r"$T = 50$", fs=24, ha="left")
    return c


def draw_far():
    from matplotlib.patches import FancyArrowPatch
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    y = 470
    xs, xe = sd.token_boxes(c, 150, y, ["the", "court", "overturned", "the", "ban"], bold=(4,))
    xe = sd.blanks(c, xe + sd.GAP, y, 39, 18, 5)
    xit, _ = sd.token_boxes(c, xe + sd.GAP, y, ["it"], bold=(0,))
    xb, xi = xs[4], xit[0]
    c.ax.add_patch(FancyArrowPatch((xi, y - 35), (xb, y - 35), arrowstyle="-|>", mutation_scale=28, lw=3.6,
                                   color="#4a4a4a", zorder=4, connectionstyle="arc3,rad=0.32"))
    c.text((xb + xi) / 2, y - 35 - 0.32 * (xi - xb) / 2 - 36, T("40 tokens back"), fs=24)
    c.text(xb, y + 60, r"$5$", fs=21, color=MUTED)
    c.text(xi, y + 60, r"$45$", fs=21, color=MUTED)
    return c


CW2 = 1150                                              # the matrix companions: a narrower canvas, same height
RAND = np.random.default_rng(11)


def rowcells(c, x0, y, s, vals, z=2):
    for j, v in enumerate(vals):
        g = 0.88 - 0.55 * abs(v)
        c.ax.add_patch(Rectangle((x0 + j * s, y), s, s, fc=(g, g, g), ec="#8a8a8a", lw=1.2, zorder=z))


def draw_order_tokens():
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    sent = ["the", "court", "overturned", "the", "ban"]
    swap = ["the", "ban", "overturned", "the", "court"]
    sd.token_boxes(c, 200, 220, sent, bold=(1, 4))
    c.text(330, 335, r"$\neq$", fs=54)
    sd.token_boxes(c, 200, 450, swap, bold=(1, 4))
    return c


def draw_length_x():
    c = Canvas(CW2, CH)
    s, d = 34, 8
    # X^(1): five rows, labelled by token
    x1, y1 = 260, 90
    for r, w in enumerate(["the", "court", "overturned", "the", "ban"]):
        rowcells(c, x1, y1 + r * s, s, EMB[w][:d])
        c.text(x1 - 14, y1 + (r + .5) * s, rf"$\mathit{{{w}}}$", fs=18, ha="right")
    c.ax.add_patch(Rectangle((x1, y1), d * s, 5 * s, fc="none", ec=INK, lw=2.6, zorder=4))
    c.text(x1 + d * s / 2, y1 - 40, r"$\mathbf{X}^{(1)}$", fs=24)
    c.text(x1 + d * s / 2, y1 + 5 * s + 32, r"$T_1 \times d$", fs=19, color=MUTED)
    # X^(2): many rows, cut in the middle
    x2, y2, top, bot, gap = 720, 90, 7, 4, 56
    for r in range(top):
        rowcells(c, x2, y2 + r * s, s, RAND.uniform(-1, 1, d))
    yb = y2 + top * s + gap
    for r in range(bot):
        rowcells(c, x2, yb + r * s, s, RAND.uniform(-1, 1, d))
    for yy, hh in ((y2, top * s), (yb, bot * s)):
        c.ax.add_patch(Rectangle((x2, yy), d * s, hh, fc="none", ec=INK, lw=2.6, zorder=4))
    c.text(x2 + d * s / 2, y2 + top * s + gap / 2, r"$\vdots$", fs=26, color=MUTED)
    c.text(x2 + d * s / 2, y2 - 40, r"$\mathbf{X}^{(2)}$", fs=24)
    c.text(x2 + d * s / 2, yb + bot * s + 32, r"$T_2 \times d$", fs=19, color=MUTED)
    return c


def draw_far_x():
    from matplotlib.patches import FancyArrowPatch
    c = Canvas(CW2 + 150, CH)
    s, d = 40, 8
    x0, y0, gap = 330, 110, 70
    words = ["the", "court", "overturned", "the", "ban"]
    ys = []
    for r, w in enumerate(words):
        ys.append(y0 + r * s)
        rowcells(c, x0, ys[-1], s, EMB[w][:d])
    yb = y0 + 5 * s + gap
    tail = [("the", 44), ("it", 45)]
    for r, (w, _) in enumerate(tail):
        rowcells(c, x0, yb + r * s, s, RAND.uniform(-1, 1, d))
    rows = [(w, y, i + 1) for i, (w, y) in enumerate(zip(words, ys))] + \
           [(w, yb + r * s, i) for r, (w, i) in enumerate(tail)]
    for w, y, i in rows:
        c.text(x0 - 14, y + s / 2, rf"$\mathit{{{w}}}$", fs=19, ha="right")
        c.text(x0 + d * s + 14, y + s / 2, rf"${i}$", fs=16, ha="left", color=MUTED)
    for yy, hh in ((y0, 5 * s), (yb, 2 * s)):
        c.ax.add_patch(Rectangle((x0, yy), d * s, hh, fc="none", ec=INK, lw=2.6, zorder=4))
    c.text(x0 + d * s / 2, y0 + 5 * s + gap / 2, r"$\vdots$", fs=26, color=MUTED)
    for y in (ys[4], yb + s):                                   # 'ban' and 'it', outlined as in -far
        c.ax.add_patch(Rectangle((x0, y), d * s, s, fc="none", ec=INK, lw=4.5, zorder=5))
    xa = x0 + d * s + 75
    c.ax.add_patch(FancyArrowPatch((xa, yb + 1.5 * s), (xa, ys[4] + s / 2), arrowstyle="-|>", mutation_scale=26,
                                   lw=3.4, color="#4a4a4a", zorder=4, connectionstyle="arc3,rad=0.5"))
    c.text(xa + 95, (yb + 1.5 * s + ys[4] + s / 2) / 2, T("40 rows back"), fs=21, ha="left")
    c.text(x0 + d * s / 2, y0 - 40, r"$\mathbf{X}$", fs=24)
    c.text(x0 + d * s / 2, yb + 2 * s + 32, r"$T \times d$", fs=19, color=MUTED)
    return c


if __name__ == "__main__":
    for tag, fn in (("table", draw_table), ("length", draw_length), ("order", draw_order), ("far", draw_far),
                    ("order-tokens", draw_order_tokens), ("length-X", draw_length_x), ("far-X", draw_far_x)):
        fn().save(f"{NAME}-{tag}", OUT)
