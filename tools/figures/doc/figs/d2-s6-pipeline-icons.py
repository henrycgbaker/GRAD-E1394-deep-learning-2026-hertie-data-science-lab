"""S6/S7 (Henry, 2026-11-26): generic layer icons to sit inside the pipeline's blocks box, matching the recurrent-layer
icon of d2-s6-pipeline-variants (four tanh units chained by terracotta recurrence arrows):
  attention: four units side by side, NOT chained; plum arcs join every unit to every other (every word to every word)
  FFN:       four units side by side, NOT chained; each has its own small net (input dot -> ReLU unit, sage arrows),
             the same at every position, nothing passing between them
Writes (same canvas as the variants, drawn with their body()/ghost_p()):
  d2-s6-pipeline-attention-only-v2.png  the 'attention alone' variant with the attention icon
  d2-s6-pipeline-block-icons.png        the transformer block with both icons (attention then FFN), x N
  d2-s6-icon-{recurrent,attention,ffn}.png  each icon alone, for reuse"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from d2_s6_common import Canvas, OUT, MUTED, C_ATT, C_MLP, TERRA, ACT, tint, W, rbox, arr

spec = importlib.util.spec_from_file_location("pv", os.path.join(HERE, "d2-s6-pipeline-variants.py"))
pv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pv)
Z, YC, XB0, XB1, BH = pv.Z, pv.YC, pv.XB0, pv.XB1, pv.BH


def icon_recurrent(c, cx, cy, gap=117, r=34, z=Z + 6):
    xs = [cx - 1.5 * gap + gap * k for k in range(4)]
    for k in range(3):
        arr(c, (xs[k] + r, cy), (xs[k + 1] - r - 2, cy), color=TERRA, lw=4, head=22, z=z)
    for x in xs:
        c.node((x, cy), r, icon="tanh", icon_color=ACT, lw=3.6, z=z + 1)


def icon_attention(c, cx, cy, gap=117, r=34, z=Z + 6, alw=3, lw=3.6):
    xs = [cx - 1.5 * gap + gap * k for k in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            p0, p2 = np.array([xs[i], cy - r]), np.array([xs[j], cy - r])
            h = gap * (0.12 + 0.16 * (j - i))
            ctrl = (p0 + p2) / 2 + np.array([0, -h * 2])
            c.ax.add_patch(FancyArrowPatch(path=Path([tuple(p0), tuple(ctrl), tuple(p2)],
                                                     [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                           arrowstyle="-", lw=alw, color=tint(C_ATT, 0.8), zorder=z))
    for x in xs:
        c.node((x, cy), r, lw=lw, z=z + 1, fc=tint(C_ATT, 0.18), ec=C_ATT)


def icon_ffn(c, cx, cy, gap=117, r=30, z=Z + 6, drop=58, dot=12, head=18, alw=3.4, lw=3.6):
    """drop, dot, head, alw, lw: the input dot's distance below the unit, its radius, the arrow head and line widths
    (defaults = the original size; smaller values for the small rows of d2-s5-pipeline-two-bodies-icons)."""
    xs = [cx - 1.5 * gap + gap * k for k in range(4)]
    for x in xs:
        c.node((x, cy + drop), dot, lw=2.6 * lw / 3.6, z=z + 1, fc="#d0d0d0", ec="#8a8a8a")
        arr(c, (x, cy + drop - dot - 2), (x, cy + r + 3), color=C_MLP, lw=alw, head=head, z=z)
        c.node((x, cy), r, icon="relu", icon_color=ACT, lw=lw, z=z + 1)


def attention_only():
    c = pv.pipe.draw()
    pv.white(c, XB0 - 8, 90, XB1 + 48, YC + BH / 2 + 90)
    bw = XB1 - XB0
    for k in (2, 1):
        rbox(c, XB0 + bw / 2 + 22 * k, YC - 22 * k, bw, BH, ec="#e4e4e4", fc="white", lw=3.0, r=20, z=Z + (2 - k))
    rbox(c, XB0 + bw / 2, YC, bw, BH, ec="#4a4a4a", fc="white", lw=3.6, r=20, z=Z + 3)
    c.text(XB0 + bw / 2 + 22, YC - 280, W("blocks"), fs=26, color=MUTED, z=Z + 5)
    c.text(XB0 + bw / 2, YC + BH / 2 + 48, r"$\times N$", fs=32, color="#cfcfcf", z=Z + 5)
    c.text(XB0 + bw / 2, YC - 100, W("attention"), fs=25, color=C_ATT, z=Z + 8)
    icon_attention(c, XB0 + bw / 2, YC + 30)
    c.text(XB0 + bw / 2, YC + 100, W("every word to every word"), fs=21, color=MUTED, z=Z + 8)
    pv.ghost_p(c)
    return c


def block_icons():
    c = pv.pipe.draw()
    pv.white(c, XB0 - 8, 90, XB1 + 48, YC + BH / 2 + 90)
    bw = XB1 - XB0
    for k in (2, 1):
        rbox(c, XB0 + bw / 2 + 22 * k, YC - 22 * k, bw, BH, ec="#bdbdbd", fc="white", lw=3.0, r=20, z=Z + (2 - k))
    rbox(c, XB0 + bw / 2, YC, bw, BH, ec="#4a4a4a", fc="white", lw=3.6, r=20, z=Z + 3)
    c.text(XB0 + bw / 2 + 22, YC - 280, W("transformer blocks"), fs=26, color=MUTED, z=Z + 5)
    c.text(XB0 + bw / 2, YC + BH / 2 + 48, r"$\times N$", fs=32, color="#111111", z=Z + 5)
    xa, xf, g = XB0 + 122, XB1 - 122, 48
    c.text(xa, YC - 100, W("attention"), fs=23, color=C_ATT, z=Z + 8)
    icon_attention(c, xa, YC + 30, gap=g, r=19)
    c.text(xf, YC - 100, W("FFN"), fs=23, color=C_MLP, z=Z + 8)
    icon_ffn(c, xf, YC + 10, gap=g, r=19)
    arr(c, (xa + 1.5 * g + 30, YC + 30), (xf - 1.5 * g - 30, YC + 30), color="#4a4a4a", lw=3.4, head=20, z=Z + 8)
    pv.ghost_p(c)
    return c


def alone(fn, name, label, col):
    c = Canvas(640, 360)
    c.text(320, 60, W(label), fs=26, color=col)
    fn(c, 320, 220)
    c.save(name, OUT)


if __name__ == "__main__":
    attention_only().save("d2-s6-pipeline-attention-only-v2", OUT)
    block_icons().save("d2-s6-pipeline-block-icons", OUT)
    alone(icon_recurrent, "d2-s6-icon-recurrent", "recurrent layer", TERRA)
    alone(icon_attention, "d2-s6-icon-attention", "attention", C_ATT)
    alone(icon_ffn, "d2-s6-icon-ffn", "FFN", C_MLP)
