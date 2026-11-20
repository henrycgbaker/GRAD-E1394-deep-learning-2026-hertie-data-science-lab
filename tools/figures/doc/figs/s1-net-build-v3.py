"""s1-net-build-v3-simple: the build of the single-hidden network (s1-net-build-v2, simple variant) with the empty
units first and the pre-activation shown on its own step (author's note on the S2 MLP slide, 2026-11-20):

  1 x   2 all units, empty   3 W1   4 b1   5 z in the hidden units   6 h1, g(.) and the curves
  7 w2  8 b2   9 z in the output unit   10 y-hat, id(.) and the line

Same canvas, positions and style as v2, so the frames line up with the v2 ones.
Writes s1-net-build-v3-simple.gif + s1-net-build-v3-simple-frames/step-NN.png.
Run: python s1-net-build-v3.py [outdir]"""
import os, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import importlib
OUTD = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], OUTD]
g = importlib.import_module("gen_net_layers")
g.OUT = OUTD
from PIL import Image
import matplotlib.pyplot as plt
from nn_style import EDGE

# the click at which each part of the figure appears; draw_net asks steps.index(key) <= step
AT = {"x": 0, "z1": 1, "z2": 1, "W1": 2, "b1": 3, "zlab1": 4, "g1": 5, "W2": 6, "b2": 7, "zlab2": 8, "g2": 9}
N = max(AT.values()) + 1


class Steps(list):
    def index(self, key, *a):
        return AT[key]


def zlabels(c, step):
    """The pre-activation z, written inside each unit until its activation replaces it with the curve."""
    dx = g.DX1[False]
    units = [((x + dx, 520), "zlab1", "g1") for x in (460, 760, 1060)] + [((760 + dx, 175), "zlab2", "g2")]
    for (x, y), key, act in units:
        if AT[key] <= step < AT[act]:
            c.node((x, y), 62, label=r"$z$", fs=38, ec=EDGE)


def build():
    fdir = f"{OUTD}/s1-net-build-v3-simple-frames"
    os.makedirs(fdir, exist_ok=True)
    paths = []
    for k in range(N):
        c = g.Canvas(g.W1[False], 1000)
        g.single(c, step=k, steps=Steps(AT), full=False)
        zlabels(c, k)
        p = f"{fdir}/step-{k + 1:02d}.png"
        c.fig.savefig(p, dpi=150, facecolor="white"); plt.close(c.fig)
        paths.append(p)
    pal = [Image.open(p).convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=96) for p in paths]
    pal[0].save(f"{OUTD}/s1-net-build-v3-simple.gif", save_all=True, append_images=pal[1:],
                duration=[1400] * (len(pal) - 1) + [3000], loop=0)


build()
print("wrote", OUTD)
