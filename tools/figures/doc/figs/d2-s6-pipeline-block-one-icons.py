"""d2-s6-pipeline-block-one-icons (Henry, 2026-11-27): d2-s6-pipeline-block-p-icons (the transformer block in colour,
attention + FFN icons on the residual line, P ringed) with the stacking greyed out: the two boxes behind the front
block drawn in the ghost grey and 'x N' in LIGHT, header 'transformer block' (one block). For the slide 'A transformer
block'; the next slide ('A stack of N transformer blocks') keeps d2-s6-pipeline-block-p-icons with the stack in colour.
Writes d2-s6-pipeline-block-one-icons.png"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT, LIGHT, W, rbox

_spec = importlib.util.spec_from_file_location("bpi", os.path.join(HERE, "d2-s6-pipeline-block-p-icons.py"))
bpi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bpi)
pv = bpi.pv
XB0, XB1, YC, BH = pv.XB0, pv.XB1, pv.YC, pv.BH


def draw():
    c = bpi.draw()
    bw = XB1 - XB0
    for k in (2, 1):                                     # the stack behind, ghosted (over the old, under the front box)
        rbox(c, XB0 + bw / 2 + 22 * k, YC - 22 * k, bw, BH, ec="#e4e4e4", fc="white", lw=3.0, r=20, z=2.5 - 0.1 * k)
    for t in c.ax.texts:
        s = t.get_text()
        if r"\times N" in s:
            t.set_color(LIGHT)
        elif "transformer blocks" in s.replace(r"\ ", " "):
            t.set_text(W("transformer block"))
    return c


if __name__ == "__main__":
    draw().save("d2-s6-pipeline-block-one-icons", OUT)
