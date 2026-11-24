"""S6 (B1, E4): the destination pipeline of d2-s6-pipeline with its blocks box swapped, on the SAME canvas, drawn with
that script's own draw() and only the blocks box (and the position box P) painted over:
  d2-s6-pipeline-rnn.png             header "layer" (an RNN layer, unrolled: one state per step); the box holds one recurrent layer (a chain of states, recurrence
                                     terracotta); the stack (x N) and P ghosted: what S5 built
  d2-s6-pipeline-attention-only.png  header "blocks"; the box holds attention alone (plum); x N and P ghosted:
                                     only the blocks box changes (S6)
  d2-s6-pipeline-block-p.png         the transformer block in colour (attention + feed-forward FFN, x N) with the position
                                     box P in colour and ringed: the big picture S6 opens on (B1) and closes on (E4)
  d2-s6-pipeline-position-zoom.png   a close crop of d2-s6-pipeline-position (X, + P, position in colour) at a size
                                     that stays legible as a reminder thumbnail (E2, "Attention is order-blind")
d2-s6-pipeline.py itself is unchanged."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from matplotlib.patches import Rectangle, Circle
from d2_s6_common import OUT, INK, MUTED, LIGHT, LIGHT_FILL, C_ATT, C_P, TERRA, ACT, tint, W, rbox, arr, line, plus

spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "d2-s6-pipeline.py"))
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)

YC = pipe.YC
XB0, XB1, BH = 1470, 2010, 290          # the blocks box of d2-s6-pipeline.draw
Z = 30                                  # everything here sits above the original drawing


def white(c, x0, y0, x1, y1):
    c.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="none", zorder=Z - 1))


def ghost_p(c):
    """Repaint the position box P (and its plus) in light ink."""
    S, Sp = 50, 26
    xp = 960 + 6 * S + 80
    yp = YC + 150
    white(c, xp - 3 * Sp - 1, YC + 34, xp + 3 * Sp + 190, yp + 4 * Sp + 60)
    white(c, xp - 34, YC - 34, xp + 34, YC + 34)
    line(c, (xp - 34, YC), (xp + 34, YC), color="#4a4a4a", lw=4, z=Z)
    for i in range(4):
        for j in range(6):
            c.ax.add_patch(Rectangle((xp - 3 * Sp + j * Sp, yp + i * Sp), Sp, Sp, fc=LIGHT_FILL, ec="#e2e2e2", lw=2,
                                     zorder=Z))
    c.ax.add_patch(Rectangle((xp - 3 * Sp, yp), 6 * Sp, 4 * Sp, fc="none", ec=LIGHT, lw=3, zorder=Z + 1))
    arr(c, (xp, yp - 6), (xp, YC + 34), color=LIGHT, lw=3.6, head=24, z=Z)
    plus(c, xp, YC, r=30, color=LIGHT, lw=3.6, z=Z + 1)
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp - 24, r"$P$", fs=28, color=LIGHT, ha="left", z=Z + 2)
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp + 26, W("position"), fs=21, color=LIGHT, ha="left", z=Z + 2)


def body(c, kind):
    white(c, XB0 - 8, 90, XB1 + 48, YC + BH / 2 + 90)
    bw = XB1 - XB0
    for k in (2, 1):                                     # the stack behind, ghosted
        rbox(c, XB0 + bw / 2 + 22 * k, YC - 22 * k, bw, BH, ec="#e4e4e4", fc="white", lw=3.0, r=20, z=Z + (2 - k))
    rbox(c, XB0 + bw / 2, YC, bw, BH, ec="#4a4a4a", fc="white", lw=3.6, r=20, z=Z + 3)
    c.text(XB0 + bw / 2 + 22, pipe.YC - 280, W("layer" if kind == "rnn" else "blocks"), fs=26, color=MUTED, z=Z + 5)
    c.text(XB0 + bw / 2, YC + BH / 2 + 48, r"$\times N$", fs=32, color=LIGHT, z=Z + 5)
    if kind == "rnn":
        xs = [XB0 + 95 + 117 * k for k in range(4)]
        for k in range(3):
            arr(c, (xs[k] + 34, YC + 10), (xs[k + 1] - 36, YC + 10), color=TERRA, lw=4, head=22, z=Z + 6)
        for x in xs:
            c.node((x, YC + 10), 34, icon="tanh", icon_color=ACT, lw=3.6, z=Z + 7)
        c.text(XB0 + bw / 2, YC - 80, W("recurrent layer"), fs=25, color=TERRA, z=Z + 8)
        c.text(XB0 + bw / 2, YC + 90, W("one state per step"), fs=21, color=MUTED, z=Z + 8)
    else:
        rbox(c, XB0 + bw / 2, YC - 10, 300, 120, W("attention"), ec=C_ATT, fc=tint(C_ATT, 0.16), lw=3.6, fs=27, r=14,
             z=Z + 6)
        c.text(XB0 + bw / 2, YC + 92, W("every word to every word"), fs=21, color=MUTED, z=Z + 8)


def variant(kind):
    c = pipe.draw()
    body(c, kind)
    ghost_p(c)
    return c


def block_p():
    """pipe.draw("body"), then P painted back in colour and ringed, and the MLP box relabelled FFN."""
    from d2_s6_common import C_MLP, cells
    from matplotlib.patches import FancyBboxPatch
    c = pipe.draw("body")
    S, Sp = 50, 26
    xp = 960 + 6 * S + 80
    yp = YC + 150
    white(c, xp - 3 * Sp - 4, yp - 4, xp + 3 * Sp + 190, yp + 4 * Sp + 60)
    cells(c, xp - 3 * Sp, yp, (4, 6), Sp, lambda i, j, v: tint(C_P, 0.15 + 0.6 * pipe.PV[i, j]), ec="white", lw=2,
          z=Z)
    c.ax.add_patch(Rectangle((xp - 3 * Sp, yp), 6 * Sp, 4 * Sp, fc="none", ec=C_P, lw=3.0, zorder=Z + 1))
    arr(c, (xp, yp - 6), (xp, YC + 34), color=C_P, lw=3.6, head=24, z=Z)
    plus(c, xp, YC, r=30, color=INK, lw=3.6, z=Z + 1)
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp - 24, r"$P$", fs=28, ha="left", z=Z + 2)
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp + 26, W("position"), fs=21, color=MUTED, ha="left", z=Z + 2)
    c.ax.add_patch(FancyBboxPatch((xp - 3 * Sp - 22, yp - 22), 6 * Sp + 190, 4 * Sp + 44,
                                  boxstyle="round,pad=0,rounding_size=14", fc="none", ec=C_P, lw=3.4,
                                  ls=(0, (5, 4)), zorder=Z + 3))
    cx = XB0 + 400                                       # the MLP box of pipe.draw, relabelled
    rbox(c, cx, YC - 40, 180, 110, W("FFN"), ec=C_MLP, fc=tint(C_MLP, 0.16), lw=3.6, fs=24, r=14, z=Z + 6)
    return c


def position_zoom():
    """X, the plus and P drawn as in d2-s6-pipeline (same cell shading), on a small canvas of their own."""
    from d2_s6_common import Canvas, C_E, cells
    c = Canvas(920, 620)
    S, Sp = 60, 34
    xx, yx = 40, 150
    cells(c, xx, yx, (4, 6), S, lambda i, j, v: tint(C_E, 0.15 + 0.6 * pipe.XV[i, j]), ec="white", lw=2.5)
    c.ax.add_patch(Rectangle((xx, yx), 6 * S, 4 * S, fc="none", ec=C_E, lw=4, zorder=5))
    c.text(xx + 3 * S, yx - 50, W("vectors") + r"$\ X$", fs=28, color=MUTED)
    yc = yx + 2 * S
    xp = xx + 6 * S + 150
    line(c, (xx + 6 * S + 6, yc), (xp - 36, yc), color="#4a4a4a", lw=4.5)
    arr(c, (xp + 36, yc), (xp + 150, yc), color="#4a4a4a", lw=4.5, head=30)
    yp = yc + 150
    cells(c, xp - 3 * Sp, yp, (4, 6), Sp, lambda i, j, v: tint(C_P, 0.15 + 0.6 * pipe.PV[i, j]), ec="white", lw=2)
    c.ax.add_patch(Rectangle((xp - 3 * Sp, yp), 6 * Sp, 4 * Sp, fc="none", ec=C_P, lw=3.6, zorder=5))
    arr(c, (xp, yp - 6), (xp, yc + 40), color=C_P, lw=4.2, head=28)
    plus(c, xp, yc, r=36, color=INK, lw=4.2)
    c.text(xp + 3 * Sp + 20, yp + 2 * Sp - 26, r"$P$", fs=32, ha="left")
    c.text(xp + 3 * Sp + 20, yp + 2 * Sp + 26, W("position"), fs=26, color=MUTED, ha="left")
    return c


if __name__ == "__main__":
    variant("rnn").save("d2-s6-pipeline-rnn", OUT)
    variant("attention").save("d2-s6-pipeline-attention-only", OUT)
    block_p().save("d2-s6-pipeline-block-p", OUT)
    position_zoom().save("d2-s6-pipeline-position-zoom", OUT)
    print("pipeline variants: rnn, attention-only, position-zoom")
