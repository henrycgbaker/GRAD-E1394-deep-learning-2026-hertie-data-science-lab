"""S7 Limit #1 (Henry, 2026-11-26): the click after d2-s6-limit-path-attn ('every position has its own arc into 10').
Now EVERY position is joined to every other (pale plum arcs, all 45 pairs: in attention each position reaches each
other in one hop), and only the 3 -> 10 arc stays thick (alpha = 0.50, as before). Same canvas, crop and nodes as
d2-s6-three-limits-rows (imported). Writes d2-s6-limit-path-attn-all.png."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image
from nn_style import Canvas

spec = importlib.util.spec_from_file_location("rows", os.path.join(HERE, "d2-s6-three-limits-rows.py"))
rows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rows)
tl = rows.tl
XS, R, N, SRC, DST = tl.XS, tl.R, tl.N, tl.SRC, tl.DST
PLUM, tint = tl.PLUM, tl.tint


def arc(c, i, j, color, lw, z):
    p, q = np.array([XS[i], Y]), np.array([XS[j], Y])
    d = (q - p) / np.linalg.norm(q - p)
    c.ax.add_patch(FancyArrowPatch(p + d * R, q - d * R, arrowstyle="-", lw=lw, color=color, zorder=z,
                                   shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=-0.3", capstyle="round"))


Y = tl.ROW[0] + 330

if __name__ == "__main__":
    c = Canvas(tl.WD, tl.HT)
    for i in range(N - 1):                                       # the old chain, ghosted as in the attn state
        c.arrow((XS[i], Y), (XS[i + 1], Y), R, R, color="#ececec", lw=3.2, head=20)
    for i in range(N):
        for j in range(i + 1, N):
            if (i + 1, j + 1) != (SRC, DST):
                arc(c, i, j, tint(PLUM, 0.32), 1.8, 1)
    c.arrow((XS[SRC - 1], Y), (XS[DST - 1], Y), R, R, color=PLUM, lw=7, head=34, rad=-0.3, z=3)
    tl.nodes(c, Y)
    for i, x in enumerate(XS):
        c.text(x, Y + R + 36, rf"${i + 1}$", fs=25, color=tl.MUTED)
    c.text(XS[SRC - 1], Y + R + 80, tl.W("from"), fs=25)
    c.text(XS[DST - 1], Y + R + 80, tl.W("to"), fs=25)
    tmp = os.path.join(HERE, "_path-all-tmp.png")
    c.fig.savefig(tmp, dpi=rows.DPI, facecolor="white")
    plt.close(c.fig)
    im = Image.open(tmp).convert("RGB")
    os.remove(tmp)
    s = rows.DPI / 150
    top, bot = tl.ROW[0] + 60, tl.ROW[0] + tl.RH + 20
    im.crop((int(rows.X0 * s), int(top * s), int(rows.X1 * s), int(bot * s))).save(
        os.path.join(HERE, "d2-s6-limit-path-attn-all.png"))
