"""d2-s5-sequence-rows: what makes a sequence different, one idea per figure (splits d2-s5-sequence-different).
All four on one canvas size, so they replace each other in place on the slide.
  -table   a table of observations, and the same table with its rows shuffled: the same data, nothing lost
  -length  any length: a sentence of T = 5 tokens and one of T = 50
  -order   X = E[ids] for 'the court overturned the ban' (T x d, d = 10, rows labelled by token), and the same rows
           reordered: 'the ban overturned the court' -- the rows carry the order, so reordering them changes meaning
  -far     far-apart dependencies: 'it' at position 45 refers back to 'ban' at position 5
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
        c.text(x + D * 62 / 2, y0 + 5 * 62 + 46, r"$T \times d = 5 \times 10$", fs=22, color=MUTED)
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


if __name__ == "__main__":
    for tag, fn in (("table", draw_table), ("length", draw_length), ("order", draw_order), ("far", draw_far)):
        fn().save(f"{NAME}-{tag}", OUT)
