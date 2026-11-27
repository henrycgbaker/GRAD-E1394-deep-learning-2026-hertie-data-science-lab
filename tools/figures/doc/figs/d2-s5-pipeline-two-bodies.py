"""d2-s5-pipeline-two-bodies: the Day 2 pipeline (d2-s6-pipeline, drawn by its own draw()) with three overbraces --
input (a static representation: text -> ids -> vectors X), body, head -- and the body box showing the two bodies of
Day 2 side by side as alternatives: a recurrent layer (S5) OR a stack of transformer blocks (S6, S7).
Frames on one canvas (same pixels), for the S5 "Day 2 in one figure" build and the Part A opener:
  d2-s5-pipeline-two-bodies.png          everything in colour
  d2-s5-pipeline-two-bodies-input.png    input lit (text, ids, X), the rest greyed
  d2-s5-pipeline-two-bodies-body.png     the body lit (both alternatives)
  d2-s5-pipeline-two-bodies-head.png     the head and next-token probabilities lit
  d2-s5-pipeline-two-bodies-s5.png       the full S5: input and head lit together, the body greyed
d2-s6-pipeline.py is unchanged.
Data are greyscale (vectors X in the C3 style, drawn so by d2-s6-pipeline itself; next-token probability bars plain grey #c8c8c8);
learned weights keep their colours (P, the body, the linear/softmax head). Done here by greyscale(), which recolours
the patches pipe.draw() made, so d2-s6-pipeline.py stays as it is."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import OUT, INK, MUTED, LIGHT, C_ATT, C_MLP, TERRA, ACT, tint, W, rbox, arr, line

spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "d2-s6-pipeline.py"))
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)

YC = pipe.YC
XB0, XB1 = 1470, 2010
Z = 30
TOP = -150                                   # extra room above the original canvas for the braces


class Stages:
    """d2-s6-pipeline.draw tests `stage in names`, i.e. name == stage: several stages lit at once."""
    def __init__(self, names):
        self.names = names

    def __eq__(self, other):
        return other in self.names

    __hash__ = None


def white(c, x0, y0, x1, y1):
    c.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="none", zorder=Z - 1))


def brace(c, x0, x1, y, label, col):
    xs = np.linspace(x0, x1, 300)
    t = (xs - x0) / (x1 - x0)
    yy = y - 18 * (np.minimum(t, 1 - t) * 2) ** 0.25
    yy[np.argmin(np.abs(t - .5))] = y - 30
    c.ax.plot(xs, yy, color=col, lw=3.4, zorder=Z + 9)
    c.text((x0 + x1) / 2, y - 64, label, fs=27, color=col, z=Z + 9)


def body(c, lit):
    white(c, XB0 - 4, 95, XB1 + 70, YC + 160)
    white(c, XB0 + 150, YC + 160, XB1 + 70, YC + 240)
    cx = (XB0 + XB1) / 2
    col_r = TERRA if lit else LIGHT
    col_t = "#4a4a4a" if lit else LIGHT
    rbox(c, cx, YC - 92, XB1 - XB0, 120, None, ec=col_r, fc=tint(TERRA, 0.12) if lit else "white", lw=3.6, r=16, z=Z + 2)
    xs = [XB0 + 50 + 56 * k for k in range(4)]
    for k in range(3):
        arr(c, (xs[k] + 22, YC - 92), (xs[k + 1] - 22, YC - 92), color=col_r, lw=3, head=16, z=Z + 3)
    for x in xs:
        c.node((x, YC - 92), 20, icon="tanh", icon_color=ACT if lit else LIGHT, ec=INK if lit else LIGHT, lw=2.6,
               z=Z + 4)
    c.text(XB0 + 300, YC - 92, W("recurrence"), fs=21, color=TERRA if lit else LIGHT, ha="left", z=Z + 5)
    c.text(cx, YC + 2, W("or"), fs=23, color=MUTED if lit else LIGHT, z=Z + 5)
    rbox(c, cx, YC + 98, XB1 - XB0, 120, None, ec=col_t, fc="white", lw=3.6, r=16, z=Z + 2)
    rbox(c, XB0 + 100, YC + 98, 150, 64, W("attention"), ec=C_ATT if lit else LIGHT,
         fc=tint(C_ATT, 0.16) if lit else "white", lw=2.6, fs=19, r=10, z=Z + 4, color=INK if lit else LIGHT)
    rbox(c, XB0 + 250, YC + 98, 110, 64, W("FFN"), ec=C_MLP if lit else LIGHT,
         fc=tint(C_MLP, 0.16) if lit else "white", lw=2.6, fs=19, r=10, z=Z + 4, color=INK if lit else LIGHT)
    c.text(XB0 + 330, YC + 98, r"$\times N$", fs=24, color=INK if lit else LIGHT, ha="left", z=Z + 5)


BAR_GREY = "#c8c8c8"                          # next-token probability bars (data: greyscale)


def gval(v):
    g = 0.72 - 0.20 * float(np.clip(v, -1, 1))
    return (g, g, g)


def greyscale(c):
    """Recolour the data glyphs pipe.draw() drew in colour: the cells of X (and its border) and the probability bars."""
    from matplotlib.colors import to_rgba, same_color
    S, xx, yx = 50, 960, pipe.YC - 100
    xbar = None
    for p in c.ax.patches:
        if not isinstance(p, Rectangle):
            continue
        x, y = p.get_xy()
        w, h = p.get_width(), p.get_height()
        fc = p.get_facecolor()
        if abs(w - S) < 1e-6 and abs(h - S) < 1e-6 and xx - 1 <= x <= xx + 5 * S + 1 and yx - 1 <= y <= yx + 3 * S + 1:
            pass                    # C3: d2-s6-pipeline now draws X grey itself (c3_style.block); leave its shading
        elif abs(w - 6 * S) < 1e-6 and abs(h - 4 * S) < 1e-6 and abs(x - xx) < 1e-6:
            if same_color(p.get_edgecolor(), pipe.C_E):
                p.set_edgecolor(INK)
        elif abs(h - 34) < 1e-6 and fc[3] > 0 and not same_color(fc, pipe.LIGHT_FILL):
            p.set_facecolor(BAR_GREY)
    return c


def draw(which=None):
    stages = {None: None, "input": Stages(("tokenise", "embed")), "body": Stages(("body",)),
              "head": Stages(("head",)), "s5": Stages(("tokenise", "embed", "head"))}[which]
    c = greyscale(pipe.draw(stages))
    H = 780
    c.ax.set_ylim(H, TOP)
    c.fig.set_size_inches(3060 / 150, (H - TOP) / 150)
    body(c, which in (None, "body"))
    lit = lambda w: which in (None, w) or (which == "s5" and w in ("input", "head"))   # noqa: E731
    brace(c, 40, 1290, 30, W("input: a static representation"), INK if lit("input") else LIGHT)
    brace(c, XB0, XB1 + 20, 30, W("body"), INK if lit("body") else LIGHT)
    brace(c, 2110, 3020, 30, W("head"), INK if lit("head") else LIGHT)
    return c


if __name__ == "__main__":
    draw().save("d2-s5-pipeline-two-bodies", OUT)
    for w in ("input", "body", "head", "s5"):
        draw(w).save(f"d2-s5-pipeline-two-bodies-{w}", OUT)
