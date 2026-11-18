"""s1-net-build-v2[-simple]: the progressive build of the single-hidden network (s1-net-build, gen_net_layers.py),
without the 'one unit first' step: all of layer 1's weights (the blue arrows into every hidden unit) appear
together, in parallel, as they are computed. Otherwise identical (same frames, timing and style).
Writes s1-net-build-v2[-simple].gif + s1-net-build-v2[-simple]-frames/step-NN.png.
Run: python s1-net-build-v2.py [outdir]"""
import os, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import importlib
OUTD = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], OUTD]
g = importlib.import_module("gen_net_layers")
g.OUT = OUTD
from PIL import Image
import matplotlib.pyplot as plt

STEPS = [s for s in g.STEPS if s != "W1-one"]     # x, W1, b1, z1, g1, W2, b2, z2, g2


def build(full=True):
    fdir = f"{OUTD}/s1-net-build-v2{g.SUF[full]}-frames"
    os.makedirs(fdir, exist_ok=True)
    paths = []
    for k in range(len(STEPS)):
        c = g.Canvas(g.W1[full], 1000)
        g.single(c, step=k, steps=STEPS, full=full)
        p = f"{fdir}/step-{k + 1:02d}.png"
        c.fig.savefig(p, dpi=150, facecolor="white"); plt.close(c.fig)
        paths.append(p)
    pal = [Image.open(p).convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=96) for p in paths]
    pal[0].save(f"{OUTD}/s1-net-build-v2{g.SUF[full]}.gif", save_all=True, append_images=pal[1:],
                duration=[1400] * (len(pal) - 1) + [3000], loop=0)


for full in (True, False):
    build(full)
print("wrote", OUTD)
