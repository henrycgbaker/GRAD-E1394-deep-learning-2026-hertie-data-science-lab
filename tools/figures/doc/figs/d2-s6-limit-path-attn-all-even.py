"""v-even (Henry, 2026-11-27, on the 'each step its own blend' and 'fully parallel' figures: "just have a similar
version to the final fig above, but remove the 3 and 10 etc and colour them all"; "just single static"): every one of
the 45 arcs in plum at one width, no thick 3 -> 10 arc, no from / to, no ghosted chain; the position numbers 1-10 kept (Henry: "keep the 1 - 10 indexes"). One static PNG,
used in both places. Writes d2-s6-limit-path-attn-all-even.png.
-from1 (Henry, 2026-11-27, on the 'fully parallel' figure: "keep the out arrows from tick 1 full, then pale out all the
rest"): the 9 arcs out of position 1 in full plum, the other 36 pale plum (tint 0.32, as in -all). Writes
d2-s6-limit-path-attn-all-from1.png.
Built on d2-s6-limit-path-attn-all:
S7 Limit #1 (Henry, 2026-11-26): the click after d2-s6-limit-path-attn ('every position has its own arc into 10').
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

def build(name, full=lambda i, j: True):
    c = Canvas(tl.WD, tl.HT)
    pale = [(i, j) for i in range(N) for j in range(i + 1, N) if not full(i, j)]
    for i, j in pale:
        arc(c, i, j, tint(PLUM, 0.32), 1.8, 1)
    for i in range(N):
        for j in range(i + 1, N):
            if full(i, j):
                arc(c, i, j, PLUM, 2.4, 2)
    tl.nodes(c, Y)
    for i, x in enumerate(XS):
        c.text(x, Y + R + 36, rf"${i + 1}$", fs=25, color=tl.MUTED)
    tmp = os.path.join(HERE, "_path-even-tmp.png")
    c.fig.savefig(tmp, dpi=rows.DPI, facecolor="white")
    plt.close(c.fig)
    im = Image.open(tmp).convert("RGB")
    os.remove(tmp)
    s = rows.DPI / 150
    top, bot = tl.ROW[0] + 60, Y + R + 70
    im.crop((int(rows.X0 * s), int(top * s), int(rows.X1 * s), int(bot * s))).save(os.path.join(HERE, name))


if __name__ == "__main__":
    build("d2-s6-limit-path-attn-all-even.png")
    build("d2-s6-limit-path-attn-all-from1.png", full=lambda i, j: i == 0)
