"""S7 (Henry, 2026-11-27): the overview "map" of attention, one layout for both sections, so the one-token
computation and the every-token computation can be laid side by side.

Layout (matrix-multiplication look, as Day 1 S2): the rows of X, Q, S, A and Z share one band (row = token,
carried straight through); K^T sits above S (its columns line up with S's columns) and V above Z (its columns line
up with Z's columns). X -> Q, K^T, V through translucent curved branches (all three curved, leaving the top of X; Henry) in the weights' colours (W_Q blue, W_K ochre,
W_V teal). S -> A through the purple "divide by sqrt(d_k), softmax" arrow. Every cell carries its number.
Steps tagged under their result: (1) score, (2) weights, (3) blend.

  ONE  (opens "Computing a contextual representation for one token"; its last frame, static, closes that section
        as the assembled computation): only row i = it of Q, S, A and Z is computed, the other rows dashed
        placeholders; K^T and V are whole (one token still needs every key and every value). Names q_i, s_i,
        alpha_i, z_i. Frames: X; + q_i, K^T, V; + s_i; + alpha_i; + z_i, dims and the equation.
  ALL  (opens "Computing every token at once"): the same canvas; frame 1 is ONE's last frame, then every row of Q,
        S, A, Z fills, one product per click; last frame: names Q, S, A, Z, dims and the equation.
  SUMMARY (closes the every-token section; Henry: no dotted band): frame 1 ALL's last frame; frame 2 the same with
        everything but X and Z = AV greyed out (a white veil with two holes): n rows in, n rows out.
Final frames have nothing highlighted. Writes d2-s6-c-map-one-1..5.png / -final.png / .gif,
d2-s6-c-map-all-1..5.png / -final.png / .gif, d2-s6-c-map-summary-1/-2.png, -final.png (= 2) and .gif.
Numbers and helpers from d2-s6-attn-unpacked; chain from d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
from c3_style import glow

n, d, dk, IT = u.n, u.d, u.dk, u.IT
PURPLE = "#8f739b"
GREYTXT = v5.GREYTXT
Sc = 66
W_, H_ = 3630, 1880
xX = 300
xQ = xX + d * Sc + 210
xS = xQ + dk * Sc + 150
xA = xS + n * Sc + 270
xZ = xA + n * Sc + 150
yb = 900                                  # top of the row band
yK = yb - 70 - dk * Sc
yV = yb - 70 - n * Sc
yR = yb + IT * Sc                         # top of row i


def curve(c, verts, col, lab, lxy):
    path = Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    c.ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=30, lw=6, color=col, alpha=0.45,
                                   zorder=2, joinstyle="round", capstyle="round"))
    c.text(*lxy, lab, fs=26, color=col)


def block(c, x, y, M, fill, rows_on, glowc=None, dec=1, fs=14):
    """rows_on: 'all' or 'one' (row i only, the rest dashed placeholders). Glow only round what is computed."""
    R, C = M.shape
    if rows_on == "one":
        if glowc:
            glow(c, x, y + IT * Sc, C * Sc, Sc, glowc)
        u.mat(c, x, y, M, Sc, fill, show=lambda i, j: i == IT, dec=dec, fs=fs)
    else:
        u.mat(c, x, y, M, Sc, fill, show=rows_on == "all", dec=dec, fs=fs, glowc=glowc)


def frame(mode, stage, stem, summary=False):
    """mode 'one' | 'all'. stage 1 X; 2 + Q, K^T, V; 3 + S; 4 + A; 5 + Z, dims, equation.
    For 'all', stage 1 is ONE's last frame (every row of the band computed only for i)."""
    c = u.Canvas(W_, H_)
    last = stage == 5
    onei = mode == "one" or stage == 1            # only row i computed: name the instance
    # ---- X and its row words (rows carry straight through the band)
    for i in range(n):
        col = u.BLUE if (onei and i == IT) else u.DARK
        c.text(xX - 16, yb + (i + .5) * Sc, u.it(u.SENT[i]), fs=22, color=col, ha="right")
    u.mat(c, xX, yb, u.X, Sc, u.fX, fs=14)
    u.name(c, xX + d * Sc / 2, yb + n * Sc + 48, r"$\mathbf{X}$")
    if onei:
        c.text(80, 90, r"$i = \mathit{it}$", fs=30, color=u.BLUE, ha="left")
    # ---- projections: X -> Q, K^T, V
    qkv = stage >= 2 or mode == "all"
    if qkv:
        xm = xX + d * Sc / 2
        yX = yb + n * Sc                                 # W_Q leaves the bottom of X (Henry), mirroring W_K, W_V
        xq0, xq1 = xm + 70, xQ + 0.5 * Sc                 # a smooth U: down out of X, up into the bottom of Q
        curve(c, [(xq0, yX + 14), (xq0 + 10, yX + 200), (xq1, yX + 200), (xq1, yX + 16)], u.BLUE,
              r"$\mathbf{W}_Q$", ((xq0 + xq1) / 2, yX + 205))   # curved, as W_K, W_V
        curve(c, [(xm + 40, yb - 14), (xm + 60, yK + dk * Sc / 2), (xS - 260, yK + dk * Sc / 2),
                  (xS - 16, yK + dk * Sc / 2)], u.OCHRE, r"$\mathbf{W}_K$", (xS - 330, yK + dk * Sc / 2 - 42))
        curve(c, [(xm - 40, yb - 14), (xm - 60, yV + 40), (xZ - 900, yV - 170), (xZ - 16, yV + n * Sc / 2 - 120)],
              u.TEAL, r"$\mathbf{W}_V$", (2030, 185))
    u.mat(c, xS, yK, u.K.T, Sc, u.fK, show=qkv, fs=13, glowc=u.OCHRE if qkv else None)
    u.words_top(c, xS, yK - 22, Sc, color=v5.PALE if qkv else u.LIGHTTXT, fs=20)
    u.name(c, xS + n * Sc + 70, yK + dk * Sc / 2, r"$\mathbf{K}^{\top}$", color=u.OCHRE if qkv else u.LIGHTTXT)
    u.mat(c, xZ, yV, u.V, Sc, u.fV, show=qkv, fs=13, glowc=u.TEAL if qkv else None)
    u.name(c, xZ + dk * Sc / 2, yV - 55, r"$\mathbf{V}$", color=u.TEAL if qkv else u.LIGHTTXT)
    for j in range(n):
        c.text(xZ + dk * Sc + 18, yV + (j + .5) * Sc, u.it(u.SENT[j]), fs=20,
               color=u.TEAL if qkv else u.LIGHTTXT, ha="left")
    # ---- the band: Q, S, A, Z
    def rows_for(k):                       # k = 1 Q, 2 S, 3 A, 4 Z
        if mode == "one" or stage == 1:
            return "one" if (mode == "all" or stage >= k + 1) else "none"
        return "all" if stage >= k + 1 else "one"
    block(c, xQ, yb, u.Q, u.fQ, rows_for(1), glowc=u.BLUE)
    block(c, xS, yb, u.S, u.fS, rows_for(2))
    block(c, xA, yb, u.A, u.fA, rows_for(3), glowc=u.PLUM, dec=2, fs=13)
    block(c, xZ, yb, u.Z, u.fZ, rows_for(4), dec=2, fs=12)
    on = lambda k: rows_for(k) != "none"                                   # noqa: E731
    allrow = lambda k: rows_for(k) == "all"                                # noqa: E731
    # softmax arrow S -> A
    xa0, xa1, ym = xS + n * Sc + 22, xA - 22, yb + n * Sc / 2
    u.arrow(c, (xa0, ym), (xa1, ym), color="#4a4a4a" if on(3) else u.LIGHT, lw=3.4)
    c.text((xa0 + xa1) / 2, ym - 100, r"$\div \sqrt{d_k}$", fs=24, color=PURPLE if on(3) else u.LIGHTTXT)
    c.text((xa0 + xa1) / 2, ym - 36, r"$\mathrm{softmax}$", fs=24, color=PURPLE if on(3) else u.LIGHTTXT)
    c.text((xa0 + xa1) / 2, ym + 36, "row-wise", fs=17, color=GREYTXT if on(3) else u.LIGHTTXT)
    # names and step tags under the band
    yn, yt, yd = yb + n * Sc + 48, yb + n * Sc + 104, yb + n * Sc + 160
    names = [(xQ, dk, r"$\mathbf{Q}$", r"$\mathbf{q}_i$", u.BLUE, 1, None),
             (xS, n, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$", r"$\mathbf{s}_i = \mathbf{q}_i\mathbf{K}^{\top}$",
              u.INK, 2, ("1 · score", u.INK)),
             (xA, n, r"$\mathbf{A}$", r"$\boldsymbol{\alpha}_i$", u.PLUM, 3, ("2 · weights", PURPLE)),
             (xZ, dk, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$", r"$\mathbf{z}_i = \boldsymbol{\alpha}_i\mathbf{V}$",
              u.INK, 4, ("3 · blend", u.TEAL))]
    for x, w, big, small, col, k, tag in names:
        lab = big if allrow(k) else small
        u.name(c, x + w * Sc / 2, yn, lab, color=col if on(k) else u.LIGHTTXT, fs=28)
        if tag:
            c.text(x + w * Sc / 2, yt, tag[0], fs=20, color=tag[1] if on(k) else u.LIGHTTXT)
    if last:
        dimsrow = [(xX, d, r"$n \times d$"), (xQ, dk, r"$n \times d_k$"), (xS, n, r"$n \times n$"),
                   (xA, n, r"$n \times n$"), (xZ, dk, r"$n \times d_v$")]
        if mode == "one":
            dimsrow = [(xX, d, r"$n \times d$"), (xQ, dk, r"$1 \times d_k$ (row $i$)"),
                       (xS, n, r"$1 \times n$ (row $i$)"), (xA, n, r"$1 \times n$ (row $i$)"),
                       (xZ, dk, r"$1 \times d_v$ (row $i$)")]
        for x, w, s in dimsrow:
            u.dims(c, x + w * Sc / 2, yd, s, fs=20)
        u.dims(c, xS + n * Sc / 2, yK + dk * Sc + 30, r"$d_k \times n$", fs=20)
        c.text(xZ + dk * Sc / 2 + 60, yV - 55, r"$n \times d_v$", fs=20, color=u.MUTED, ha="left")
        # the whole computation, as one equation, top left of the free space above A
        q, s = (r"$\mathbf{Q}$", r"$\mathbf{Z}$") if mode == "all" else (r"$\mathbf{q}_i$", r"$\mathbf{z}_i$")
        v5.chain(c, W_ / 2, yd + 110, [(s, u.INK), (r"$\,=\,$", u.INK), (r"$\mathrm{softmax}\,($", PURPLE),
                 (q, u.BLUE), (r"$\mathbf{K}^{\top}$", u.OCHRE), (r"$\,/\,\sqrt{d_k}$", PURPLE),
                 (r"$)$", PURPLE), (r"$\,\mathbf{V}$", u.TEAL)], fs=32, ha="center", va="center")
    if summary:                            # (Henry) no dotted band; X and Z = AV in full, everything else greyed out
        from matplotlib.path import Path as _P
        def rect(x0_, y0_, x1_, y1_, ccw=False):
            v = [(x0_, y0_), (x1_, y0_), (x1_, y1_), (x0_, y1_), (x0_, y0_)]
            return v[::-1] if ccw else v
        keepX = rect(0, yb - 16, xX + d * Sc + 12, yd + 40, ccw=True)
        keepZ = rect(xZ - 40, yb - 16, xZ + dk * Sc + 40, yd + 40, ccw=True)
        verts = rect(-10, -10, W_ + 10, H_ + 10) + keepX + keepZ
        codes = ([_P.MOVETO] + [_P.LINETO] * 3 + [_P.CLOSEPOLY]) * 3
        c.ax.add_patch(PathPatch(_P(verts, codes), fc="white", ec="none", alpha=0.85, zorder=50))
    u.save(c, stem, W_, H_)


def gif(stems, out, dur, width=2000):
    frames = []
    for s in stems:
        im = Image.open(os.path.join(HERE, f"{s}.png")).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(os.path.join(HERE, out), save_all=True, append_images=frames[1:], duration=dur, loop=0,
                   optimize=True)


if __name__ == "__main__":
    for mode in ("one", "all"):
        stems = []
        for st in range(1, 6):
            stem = f"d2-s6-c-map-{mode}-{st}"
            frame(mode, st, stem)
            stems.append(stem)
        shutil.copy(os.path.join(HERE, f"{stems[-1]}.png"), os.path.join(HERE, f"d2-s6-c-map-{mode}-final.png"))
        gif(stems, f"d2-s6-c-map-{mode}.gif", [2200, 2400, 2400, 2400, 6000])
    frame("all", 5, "d2-s6-c-map-summary-1")                    # the full computation
    frame("all", 5, "d2-s6-c-map-summary-2", summary=True)      # + just X and Z = AV
    shutil.copy(os.path.join(HERE, "d2-s6-c-map-summary-2.png"), os.path.join(HERE, "d2-s6-c-map-summary-final.png"))
    gif(["d2-s6-c-map-summary-1", "d2-s6-c-map-summary-2"], "d2-s6-c-map-summary.gif", [3500, 5000])
