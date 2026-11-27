"""S7 (Henry, 2026-11-27): 'Reading A' as click-throughs, v3 of the heatmap (v2: d2-s6-attn-unpacked-heatmap-v2).
The heatmap of v2 stays on the left, unchanged, in every frame (queries blue, keys ochre, bold axis labels); the frames
build a panel on its right, so nothing jumps:
  0  the whole figure greyed out; 1 the queries in blue; 2 the keys in ochre; 3 the weights A (numbers, plum glow)
  4  row i = it shaded and boxed in plum (the score-figure highlight template)
  5  + just that row as a purple histogram over the key words (bars = the weights, they sum to 1): one token's
     weights are a distribution over every token of the sequence
  6  the panel becomes every row's histogram, stacked, each in the band of its heatmap row (row it full purple, the
     rest lighter): every row of A is such a distribution
  7  (Henry, 2026-11-27: "highlight both of the 'the' and show how they are different") rows 'the' (1) and 'the' (2)
     shaded and boxed in plum instead of row it, and their two histograms full purple in the stacked panel (the rest
     lighter): with position in the token vectors the first 'the' looks at court, the second at ban
Writes d2-s6-c-heatmap-v3-0..7.png, d2-s6-c-heatmap-v3-final.png (= 6) and d2-s6-c-heatmap-v3.gif.
With D2_NOPOS=1 (no position vectors, same weights; for part E) every output name gets -nopos: there frame 7 shows the
two 'the' rows identical."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
from d2_common import tint
n, IT = u.n, u.IT
THE = [0, 3]
SUF = "-nopos" if u.NOPOS else ""
PURPLE = "#8f739b"
Sc = 78
x0, y0 = 390, 300
xp = x0 + n * Sc + 200                          # right panel
W_, H_ = xp + n * Sc + 140, 1060


def axis_words(c, y):
    u.words_top(c, xp, y, Sc, fs=22, color=u.OCHRE)


def frame(stage):
    """0 all greyed; 1 + queries blue; 2 + keys ochre; 3 + the weights A; 4 + row it; 5 its histogram; 6 every row's."""
    c = u.Canvas(W_, H_)
    q_on, k_on, a_on, r_on = stage >= 1, stage >= 2, stage >= 3, stage >= 4
    rows = THE if stage == 7 else [IT]
    fr = stage
    u.words_left(c, x0 - 30, y0, Sc, fs=26, color=u.BLUE if q_on else u.LIGHTTXT)
    u.words_top(c, x0, y0 - 24, Sc, fs=26, color=u.OCHRE if k_on else u.LIGHTTXT)
    if a_on:
        u.mat(c, x0, y0, u.A, Sc, u.fA, dec=2, fs=16, glowc=u.PLUM)
    else:
        u.mat(c, x0, y0, u.A, Sc, u.fA, numbers=False, fade=True)
    if r_on:
        for r in rows:
            c.ax.add_patch(Rectangle((x0, y0 + r * Sc), n * Sc, Sc, fc=u.PLUM, ec="none", alpha=0.22, zorder=5))
            u.box(c, x0, y0 + r * Sc, 1, n, Sc, color=u.PLUM, lw=5)   # template: tint + box
    c.text(x0 + n * Sc / 2, 50, r"$\mathbf{keys:\ who\ is\ looked\ at}$", fs=26,
           color=u.OCHRE if k_on else u.LIGHTTXT)
    c.ax.text(45, y0 + n * Sc / 2, r"$\mathbf{queries:\ who\ asks}$", fontsize=26,
              color=u.BLUE if q_on else u.LIGHTTXT, rotation=90, ha="center", va="center")
    stage = min(stage, 6) - 3                   # 5 -> 2 (histogram), 6 and 7 -> 3 (stacked)
    if stage == 2:                              # one row as a histogram, full height of the panel
        base, top = y0 + n * Sc, y0 + 40
        hmax = 0.6
        c.ax.plot([xp - 10, xp + n * Sc + 10], [base, base], color="#555555", lw=2, zorder=3)
        for t in (0.0, 0.2, 0.4, 0.6):
            yy = base - (base - top) * t / hmax
            c.ax.plot([xp - 18, xp - 8], [yy, yy], color="#555555", lw=1.6)
            c.text(xp - 26, yy, f"${t:.1f}$", fs=17, color=u.MUTED, ha="right")
        for j in range(n):
            h = (base - top) * u.A[IT, j] / hmax
            c.ax.add_patch(Rectangle((xp + j * Sc + 10, base - h), Sc - 20, h, fc=tint(PURPLE, 0.75), ec=PURPLE,
                                     lw=1.6, zorder=4))
            c.text(xp + (j + .5) * Sc, base - h - 16, f"${u.A[IT, j]:.2f}$", fs=13, color=u.DARK)
        axis_words(c, y0 - 24)
        c.text(xp + n * Sc / 2, 50, r"$\boldsymbol{\alpha}_i,\ i = \mathit{it}$", fs=28, color=PURPLE)
    if stage == 3:                              # every row as a histogram, in its heatmap row's band
        for i in range(n):
            yb = y0 + (i + 1) * Sc - 4
            c.ax.plot([xp - 6, xp + n * Sc + 6], [yb, yb], color="#9a9a9a", lw=1.2, zorder=3)
            on = i in rows
            col = PURPLE if on else tint(PURPLE, 0.55)
            for j in range(n):
                h = (Sc - 10) * u.A[i, j] / 0.55
                c.ax.add_patch(Rectangle((xp + j * Sc + 12, yb - h), Sc - 24, h, fc=col, ec="none", zorder=4,
                                         alpha=1 if on else 0.85))
        axis_words(c, y0 - 24)
        c.text(xp + n * Sc / 2, 50, r"$\mathbf{every\ row\ of}\ \mathbf{A}$", fs=26, color=PURPLE)
    u.save(c, f"d2-s6-c-heatmap-v3-{fr}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(8):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-heatmap-v3-{s}{SUF}.png")).convert("RGB")
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, f"d2-s6-c-heatmap-v3-6{SUF}.png"),
                os.path.join(HERE, f"d2-s6-c-heatmap-v3-final{SUF}.png"))
    frames[0].save(os.path.join(HERE, f"d2-s6-c-heatmap-v3{SUF}.gif"), save_all=True, append_images=frames[1:],
                   duration=[1800, 1800, 1800, 2400, 2400, 3200, 3200, 5000], loop=0, optimize=True)
