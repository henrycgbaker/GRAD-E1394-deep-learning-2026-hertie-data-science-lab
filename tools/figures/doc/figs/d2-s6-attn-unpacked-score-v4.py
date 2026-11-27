"""S7 (Henry, 2026-11-27): score scan, v4 of d2-s6-attn-unpacked-score (v3 = first scanning version).
Generic indices: q_i, K^T, s_i, cells s_ij, with the worked instance named once, "i = it", left of the query row.
The key words over s_i are pale ochre: they label which key each score came from (corresponding, not the same thing).
Frames: 1 empty; 2..10 key j = 1..9 scored (ochre box on column k_j, "k_j, j = .." below it, a pale ochre arrow from
that column to the cell s_ij it produces, the cell boxed and filled); 11 every key scored, 'ban' outlined, an
underbrace under s_i ("scores of token i (it) against every key"), dimensions.
Writes d2-s6-c-score-v4-1..11.png and d2-s6-c-score-v4.gif. Numbers and helpers from d2-s6-attn-unpacked (imported)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
n, dk, IT, BAN = u.n, u.dk, u.IT, u.BAN
PALE = tuple(0.5 * np.array(to_rgb(u.OCHRE)) + 0.5)            # ochre mixed half with white
GREYTXT = "#666666"


def brace(c, x0, x1, y, h=26, color=GREYTXT, lw=2.4):
    """Horizontal curly brace opening upwards (an underbrace) from x0 to x1, top at y, tip at y + h."""
    t = np.linspace(0, 1, 60)
    xm, q = (x0 + x1) / 2, h / 2
    for a, b, s in ((x0, xm, 1), (xm, x1, -1)):
        # each half: rise from the end to the middle line, then into the tip
        xs = a + (b - a) * t
        ramp = (1 - np.cos(np.pi * np.clip(t * 4, 0, 1))) / 2         # quick turn at the outer end
        tip = (1 - np.cos(np.pi * np.clip((t - .75) * 4, 0, 1))) / 2  # quick turn into the tip
        if s < 0:
            ramp, tip = tip[::-1], ramp[::-1]
            ramp, tip = (1 - np.cos(np.pi * np.clip((1 - t) * 4, 0, 1))) / 2, (1 - np.cos(np.pi * np.clip(((1 - t) - .75) * 4, 0, 1))) / 2
        ys = y + q * ramp + q * tip
        c.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=6)


def frame(f):
    """f = 0: empty; 1..n: key j = f-1 being scored (cells 0..j filled); n+1: all scored, brace, dims."""
    Sx = Sy = 92
    W_, H_ = 2700, 960
    c = u.Canvas(W_, H_)
    yK, yN = 300, 70
    yc = yK + dk * Sy / 2
    xq = 300
    xK = xq + dk * Sx + 130
    xs = xK + n * Sx + 130
    u.mat(c, xq, yc - Sy / 2, u.Q[IT:IT + 1], Sx, u.fQ, fs=18, Sy=Sy, glowc=u.BLUE)
    u.name(c, xq + dk * Sx / 2, yN, r"$\mathbf{q}_{i}$", color=u.BLUE)
    c.text(xq - 28, yc, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="right")
    c.text(xq + dk * Sx + 65, yc, r"$\times$", fs=34, color=u.DARK)
    u.mat(c, xK, yK, u.K.T, Sx, u.fK, fs=18, Sy=Sy, glowc=u.OCHRE)
    u.words_top(c, xK, yK - 22, Sx, color=u.OCHRE)
    u.name(c, xK + n * Sx / 2, yN, r"$\mathbf{K}^{\top}$", color=u.OCHRE)
    c.text(xK + n * Sx + 65, yc, r"$=$", fs=34, color=u.DARK)
    last = n - 1 if f > n else f - 1
    u.mat(c, xs, yc - Sy / 2, u.S[IT:IT + 1], Sx, u.fS, show=lambda i, j: j <= last, dec=2, fs=15, Sy=Sy)
    u.words_top(c, xs, yc - Sy / 2 - 10, Sx, color=PALE)
    u.name(c, xs + n * Sx / 2, yN, r"$\mathbf{s}_{i}$")
    ybot = yK + dk * Sy                                          # bottom of K^T
    yb = ybot + 50
    if 1 <= f <= n:
        j = f - 1
        u.box(c, xK + j * Sx, yK, dk, 1, Sx, color=u.OCHRE, lw=5, Sy=Sy)
        u.box(c, xs + j * Sx, yc - Sy / 2, 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
        c.text(xK + (j + .5) * Sx, yb, rf"$\mathbf{{k}}_{{j}},\ j = {j + 1}$", fs=24, color=u.OCHRE)
        c.text(xs + (j + .5) * Sx, yc + Sy / 2 + 38, rf"$s_{{i{j + 1}}}$", fs=22, color=u.INK)
        a = (xK + (j + .5) * Sx + 10, yb + 40)                 # under the k_j label
        b = (xs + (j + .5) * Sx, yc + Sy / 2 + 72)              # under the s_ij label
        c.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=26, lw=3, color=PALE,
                                       connectionstyle="arc3,rad=0.25", shrinkA=0, shrinkB=0, zorder=5))
    if f > n:
        u.box(c, xK + BAN * Sx, yK, dk, 1, Sx, color=u.OCHRE, lw=5, Sy=Sy)
        u.box(c, xs + BAN * Sx, yc - Sy / 2, 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
        brace(c, xs + 4, xs + n * Sx - 4, yc + Sy / 2 + 18, h=30)
        c.text(xs + n * Sx / 2, yc + Sy / 2 + 80, r"scores of token $i$ ($\mathit{it}$) against every key",
               fs=22, color=GREYTXT)
        u.dims(c, xq + dk * Sx / 2, yb, r"$1 \times d_k$")
        c.text(xK + n * Sx / 2, yb, r"$j = 1, \dots, n$", fs=24, color=u.OCHRE)
        u.dims(c, xK + n * Sx / 2, yb + 50, r"$d_k \times n$")
        u.dims(c, xs + n * Sx / 2, yb + 50, r"$1 \times n$")
    u.save(c, f"d2-s6-c-score-v4-{f + 1}", W_, H_)


if __name__ == "__main__":
    frames = []
    for f in range(n + 2):
        frame(f)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-score-v4-{f + 1}.png")).convert("RGB")
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    dur = [2000] + [1100] * n + [5000]
    frames[0].save(os.path.join(HERE, "d2-s6-c-score-v4.gif"), save_all=True, append_images=frames[1:], duration=dur,
                   loop=0, optimize=True)
