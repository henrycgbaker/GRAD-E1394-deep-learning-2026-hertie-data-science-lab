"""S6 (E1, "What attention assumes"): attention as a trade, for beside the assumes / buys / costs table.
  d2-s6-assumes-trade-1.png   a balance: on the left pan what attention buys (one hop, a summary per word, fully
                              parallel), the beam tipped towards it
  d2-s6-assumes-trade-2.png   + on the right pan what it costs (an n x n table: n^2; no sense of order): nearly level,
                              a trade, not a free lunch          (.gif plays 1 -> 2; .png = frame 2)
  d2-s6-assumes-trade-alt.png the same five points as small reminder pictures in the S6 grammar (three buys in plum:
                              the 3 -> 10 arc, the fan-in into "it", all ten at tick 1; two costs: the n x n squares
                              growing, a shuffled sentence giving the same rows)
Main: best as the one-glance summary of "a trade".  Alternate: best when the class should recognise each point
from the figure that taught it (A2, B2, E2, E3)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle, FancyArrowPatch
from d2_common import Canvas, OUT, PLUM, TERRA, MUTED, INK, ACT, tint
from d2_s5_attn_common import Anim, W, it

WD, HT = 2200, 1100
PX, PY = 1100, 430             # pivot
L = 720                        # half beam
BUYS = [W("one hop, any two words"), W("a summary per word"), W("fully parallel")]
COSTS = [r"$n \times n$" + W(" scores:") + r" $n^2$", W("no sense of order")]


def chip(c, x, y, label, col, w=620, z=6):
    c.ax.add_patch(FancyBboxPatch((x - w / 2, y - 34), w, 68, boxstyle="round,pad=0,rounding_size=14",
                                  fc=tint(col, 0.16), ec=col, lw=3, zorder=z))
    c.text(x, y, label, fs=27, z=z + 2)


def balance(c, costs):
    ang = np.deg2rad(-9 if not costs else -3)          # negative: left side down (y grows downward)
    dx, dy = L * np.cos(ang), -L * np.sin(ang)
    lx, ly, rx, ry = PX - dx, PY + dy, PX + dx, PY - dy
    # stand
    c.ax.add_patch(Polygon([(PX - 110, 1010), (PX + 110, 1010), (PX + 14, PY + 10), (PX - 14, PY + 10)],
                           closed=True, fc="#e6e6e6", ec="#9a9a9a", lw=2.4, zorder=1))
    c.ax.plot([PX - 260, PX + 260], [1012, 1012], color="#9a9a9a", lw=5, solid_capstyle="round", zorder=1)
    c.ax.plot([lx, rx], [ly, ry], color="#555555", lw=9, solid_capstyle="round", zorder=3)
    c.ax.add_patch(Circle((PX, PY), 18, fc="white", ec="#555555", lw=4, zorder=4))
    for x, y, items, col, title in ((lx, ly, BUYS, PLUM, W("what it buys")),
                                    (rx, ry, COSTS if costs else [], TERRA, W("what it costs"))):
        pan_y = y + 330
        for s in (-1, 1):
            c.ax.plot([x, x + s * 290], [y, pan_y], color="#9a9a9a", lw=2.2, zorder=2)
        c.ax.plot([x - 310, x + 310], [pan_y, pan_y], color="#555555", lw=7, solid_capstyle="round", zorder=3)
        c.text(x, y - 60, title, fs=30, color=col if (items or col == PLUM) else "#c4c4c4")
        for k, lab in enumerate(reversed(items)):
            chip(c, x, pan_y - 46 - 78 * k, lab, col)
    c.text(PX, 70, W("attention assumes any word can matter to any other, and order matters not at all"), fs=28)
    if costs:
        c.text(PX, 1060, W("a trade, as with the convolution: what it assumes buys three things and costs two"),
               fs=25, color=MUTED)


# ---------------------------------------------------------------- alternate: five small reminder pictures
def mini_hop(c, x0, y0):
    xs = [x0 + 40 + 46 * i for i in range(10)]
    for i in range(9):
        c.ax.plot([xs[i] + 12, xs[i + 1] - 12], [y0 + 150] * 2, color="#e2e2e2", lw=2.5, zorder=1)
    c.ax.add_patch(FancyArrowPatch((xs[2], y0 + 136), (xs[9], y0 + 136), arrowstyle="-|>", mutation_scale=20,
                                   lw=4, color=PLUM, shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=-0.45",
                                   zorder=2))
    for i, x in enumerate(xs):
        c.ax.add_patch(Circle((x, y0 + 150), 12, fc=tint("#9a9a9a", 0.3) if i in (2, 9) else "white", ec=INK, lw=2.4,
                              zorder=3))


def mini_fan(c, x0, y0):
    ws = [0.04, 0.18, 0.06, 0.04, 0.49, 0.03, 0.04, 0.03, 0.10]
    xs = [x0 + 40 + 50 * i for i in range(9)]
    tx, ty = x0 + 40 + 50 * 6, y0 + 200
    for i, x in enumerate(xs):
        a = ws[i] / 0.49
        c.ax.add_patch(FancyArrowPatch((x, y0 + 60), (tx, ty - 18), arrowstyle="-|>", mutation_scale=10 + 10 * a,
                                       lw=1 + 6 * a, color=tint(PLUM, 0.25 + 0.75 * a), shrinkA=0, shrinkB=0, zorder=2))
        c.ax.add_patch(Rectangle((x - 16, y0 + 40), 32, 20, fc="#d9d9d9", ec="none", zorder=3))
    c.ax.add_patch(FancyBboxPatch((tx - 34, ty - 18), 68, 40, boxstyle="round,pad=0,rounding_size=8",
                                  fc=tint("#5f86a8", 0.15), ec="#5f86a8", lw=2.4, zorder=4))
    c.text(tx, ty + 2, it("it"), fs=20, color="#5f86a8", z=6)


def mini_ticks(c, x0, y0):
    xs = [x0 + 40 + 46 * i for i in range(10)]
    for x in xs:
        c.ax.add_patch(Circle((x, y0 + 130), 13, fc="white", ec=INK, lw=2.4, zorder=3))
        c.ax.add_patch(Circle((x, y0 + 130), 19, fc="none", ec=PLUM, lw=2.4, zorder=3))
        c.text(x, y0 + 88, r"$1$", fs=18, color=PLUM)


def mini_square(c, x0, y0):
    for k, (n, s) in enumerate(((4, 11), (8, 11), (16, 11))):
        xx = x0 + 40 + [0, 90, 230][k]
        side = n * s
        c.ax.add_patch(Rectangle((xx, y0 + 196 - side), side, side, fc=tint(PLUM, 0.4), ec=PLUM, lw=1.6, zorder=3))
        c.text(xx + side / 2, y0 + 224, rf"$n={n}$", fs=19, color=MUTED)


def mini_shuffle(c, x0, y0):
    for r, (sent, hl) in enumerate(((["the", "court", "...", "ban"], 1), (["the", "ban", "...", "court"], 3))):
        y = y0 + 60 + 90 * r
        c.text(x0 + 20, y, r"$\mathit{" + r"\ ".join(w for w in sent if w != "...") + "}$", fs=22, ha="left")
        c.ax.add_patch(Rectangle((x0 + 300, y - 16), 150, 32, fc="#d9d9d9", ec="#8a8a8a", lw=1.4, zorder=3))
    c.text(x0 + 235, y0 + 236, it("court") + W(": the same row"), fs=21, color=TERRA)


def alt(c):
    panels = [(mini_hop, W("one hop"), PLUM), (mini_fan, W("a summary per word"), PLUM),
              (mini_ticks, W("fully parallel"), PLUM), (mini_square, r"$n^2$" + W(" cost"), TERRA),
              (mini_shuffle, W("no sense of order"), TERRA)]
    pw = 520
    c.text(40 + 1.5 * pw, 50, W("what it buys"), fs=28, color=PLUM)
    c.text(40 + 4 * pw, 50, W("what it costs"), fs=28, color=TERRA)
    for k, (fn, lab, col) in enumerate(panels):
        x0 = 40 + k * pw + (30 if k >= 3 else 0)
        c.ax.add_patch(FancyBboxPatch((x0, 90), pw - 30, 340, boxstyle="round,pad=0,rounding_size=16",
                                      fc="#fafafa", ec=tint(col, 0.6), lw=2.4, zorder=0))
        fn(c, x0 + 10, 110)
        c.text(x0 + (pw - 30) / 2, 395, lab, fs=24, color=col)


if __name__ == "__main__":
    an = Anim("d2-s6-assumes-trade", WD, HT)
    an.add(lambda c: balance(c, False), 2800)
    an.add(lambda c: balance(c, True), 4500)
    an.write_gif()
    an.static(lambda c: balance(c, True))
    c = Canvas(2700, 460)
    alt(c)
    c.save("d2-s6-assumes-trade-alt", OUT)
    print("assumes-trade 2 frames + alt")
