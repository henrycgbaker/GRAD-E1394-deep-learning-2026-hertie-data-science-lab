"""d2-s5-pipeline-two-bodies-icons (Henry, 2026-11-26): d2-s5-pipeline-two-bodies with the plain 'attention' and 'FFN' boxes in
the lower (transformer) row of the body box replaced by the small generic icons (attention: four units, all-to-all arcs;
FFN: four ReLU units on their own inputs). Imports d2-s5-pipeline-two-bodies (unchanged), redraws only the inside of its
lower box. Labels above the icons, x N as before; greyed frames grey the icons too.
Writes d2-s5-pipeline-two-bodies-icons.png and d2-s5-pipeline-two-bodies-{input,body,head,s5}-icons.png"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT, INK, LIGHT, C_ATT, C_MLP, W, rbox
from d2_s6_blockicons import pi, white, _grey

_spec = importlib.util.spec_from_file_location("tb", os.path.join(HERE, "d2-s5-pipeline-two-bodies.py"))
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)
XB0, XB1, YC, Z = tb.XB0, tb.XB1, tb.YC, tb.Z
YL = YC + 98                                     # the lower row's centre line


def _unit_icon(c, fn, cx, cy, lit, **kw):
    if lit:
        fn(c, cx, cy, **kw)
    else:
        _grey(c, lambda c_, x, y, gap, r, z: fn(c_, x, y, gap=gap, r=r, z=z, **{k: v for k, v in kw.items()
                                                                                if k not in ("gap", "r", "z")}),
              cx, cy, kw["gap"], kw["r"], kw["z"])


def draw(which=None):
    c = tb.draw(which)
    lit = which in (None, "body")
    z = Z + 8
    top, bot = YL - 66, YL + 60                                 # the lower box, grown downwards to hold the icons
    mid = (top + bot) / 2
    for t in c.ax.texts:                                         # the old boxes' labels and x N
        x, y = t.get_position()
        if XB0 < x < XB1 and YL - 60 < y < YL + 60 and any(k in t.get_text() for k in ("FFN", "attention", "times")):
            t.set_visible(False)
    white(c, XB0 - 2, top - 2, XB1 + 6, bot + 6, z=z - 1)
    rbox(c, (XB0 + XB1) / 2, mid, XB1 - XB0, bot - top, None, ec="#4a4a4a" if lit else LIGHT, fc="white", lw=3.6, r=16,
         z=z)
    xa, xf = XB0 + 100, XB0 + 290
    for cx, name in ((xa, "attention"), (xf, "FFN")):
        c.text(cx, top + 26, W(name), fs=21, color=INK if lit else LIGHT, z=z + 3)
    _unit_icon(c, pi.icon_attention, xa, top + 97, lit, gap=40, r=13, z=z + 1, alw=2.6, lw=3.0)
    _unit_icon(c, pi.icon_ffn, xf, top + 66, lit, gap=40, r=13, z=z + 1, drop=42, dot=8, head=13, alw=2.8, lw=3.0)
    c.text(XB0 + 410, mid, r"$\times N$", fs=26, color=INK if lit else LIGHT, ha="left", z=z + 3)
    return c


if __name__ == "__main__":
    draw().save("d2-s5-pipeline-two-bodies-icons", OUT)
    for w in ("input", "body", "head", "s5"):
        draw(w).save(f"d2-s5-pipeline-two-bodies-{w}-icons", OUT)
