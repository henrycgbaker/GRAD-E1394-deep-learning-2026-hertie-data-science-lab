"""S7 (Henry, 2026-11-27): "Computing every token at once", the three steps in the one-token visual language
(score v5, weights v2, blend v6): the one-token row becomes every row. Each animation scans the rows: row i = it first
(the row computed in the one-token section), then the other rows in order. The scanned row is shaded (alpha 0.22) and
boxed in its own colour (q_i blue, alpha_i purple); the row it produces is boxed in ink and filled; the label beside it
names the row ("row i = 3", blue). Last frames: nothing highlighted, braces, dimensions. Every cell carries its number.

  score    Q (n x d_k) x K^T (d_k x n) = S (n x n): q_i row by row against every key.
           Underbrace: "scores of every query against every key".
  weights  S -> divide by sqrt(d_k), softmax along each row -> A (n x n): each row of S into the matching row of A,
           "sum = 1" beside it. Underbrace: "weights of every query over every key: each row sums to 1"; then one
           overlay frame: 'ban' in row it (0.52), dotted purple arrow from a small grey note (as weights v2).
  blend    A (n x n) x V (n x d_v) = Z (n x d_v): alpha_i row by row, times V, into z_i (V itself is not highlighted: every row uses all of it; Henry).
           Overbrace on Z: "contextual representations of every token"; underbrace: "every value, times its weight,
           summed, for every token".
Writes d2-s6-c-all-{score,weights,blend}-NN.png, -final.png and .gif. Numbers and helpers from d2-s6-attn-unpacked;
chain and brace from d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
n, dk, IT, BAN = u.n, u.dk, u.IT, u.BAN
PURPLE = "#8f739b"
PALE, GREYTXT = v5.PALE, v5.GREYTXT
PALEBLUE = tuple(0.5 * np.array(to_rgb(u.BLUE)) + 0.5)
PALETEAL = tuple(0.45 * np.array(to_rgb(u.TEAL)) + 0.55)
ORDER = [IT] + [i for i in range(n) if i != IT]          # row it first, then the rest
Sc = 70


def tint(c, x, y, w, h, col, a=0.22):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=col, ec="none", alpha=a, zorder=5))


def done_rows(k):
    """Rows computed after k scan steps (k = 0: none; k = n: all)."""
    return set(ORDER[:k])


def qwords(c, x, y, cur=None, hl=True):
    """Query words left of a row block: pale blue; the current row in full blue."""
    for i in range(n):
        col = u.BLUE if (i == cur and hl) else PALEBLUE
        c.text(x - 16, y + (i + .5) * Sc, u.it(u.SENT[i]), fs=20, color=col, ha="right")


def rowlabel(c, x, y, i):
    c.text(x + 18, y + (i + .5) * Sc, rf"row $i = {i + 1}$" + (r" ($\mathit{it}$)" if i == IT else ""), fs=19,
           color=u.BLUE, ha="left")


def score(k, stem):
    """k = 0 empty; 1..n rows done (current = ORDER[k-1]); n + 1 final."""
    W_, H_ = 2460, 1260
    c = u.Canvas(W_, H_)
    y0 = 370
    xQ = 330
    xK = xQ + dk * Sc + 130
    xS = xK + n * Sc + 130
    yK = y0 + (n - dk) * Sc / 2
    cur = ORDER[k - 1] if 1 <= k <= n else None
    fin = k > n
    done = done_rows(min(k, n))
    qwords(c, xQ, y0, cur)
    u.mat(c, xQ, y0, u.Q, Sc, u.fQ, fs=15, glowc=u.BLUE)
    u.name(c, xQ + dk * Sc / 2, y0 - 60, r"$\mathbf{Q}$", color=u.BLUE)
    c.text(xQ + dk * Sc + 65, y0 + n * Sc / 2, r"$\times$", fs=34, color=u.DARK)
    u.mat(c, xK, yK, u.K.T, Sc, u.fK, fs=15, glowc=u.OCHRE)
    u.words_top(c, xK, yK - 22, Sc, color=PALE, fs=20)
    u.name(c, xK + n * Sc / 2, yK - 200, r"$\mathbf{K}^{\top}$", color=u.OCHRE)
    c.text(xK + n * Sc + 65, y0 + n * Sc / 2, r"$=$", fs=34, color=u.DARK)
    u.mat(c, xS, y0, u.S, Sc, u.fS, show=lambda i, j: i in done, fs=15)
    u.words_top(c, xS, y0 - 22, Sc, color=PALE, fs=20)
    u.name(c, xS + n * Sc / 2, y0 - 205, r"$\mathbf{S}$")
    if cur is not None:
        tint(c, xQ, y0 + cur * Sc, dk * Sc, Sc, u.BLUE)
        u.box(c, xQ, y0 + cur * Sc, 1, dk, Sc, color=u.BLUE, lw=5)
        u.box(c, xS, y0 + cur * Sc, 1, n, Sc, color=u.INK, lw=4.5)
        rowlabel(c, xS + n * Sc, y0, cur)
    if fin:
        yb = y0 + n * Sc + 18
        v5.brace(c, xS + 4, xS + n * Sc - 4, yb, h=30)
        v5.chain(c, xS + n * Sc / 2, yb + 76, [("scores of every ", GREYTXT), ("query", u.BLUE),
                 (" against every ", GREYTXT), ("key", u.OCHRE)], fs=19, ha="center", va="center")
        u.dims(c, xS + n * Sc / 2, yb + 130, r"$n \times n$")
        u.dims(c, xQ + dk * Sc / 2, y0 + n * Sc + 50, r"$n \times d_k$")
        u.dims(c, xK + n * Sc / 2, yK + dk * Sc + 50, r"$d_k \times n$")
        c.text(xS + n * Sc / 2, yb + 200, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$", fs=26, color=u.DARK)
    u.save(c, stem, W_, H_)


def weights(k, stem, ban=False):
    W_, H_ = 2300, 1280
    c = u.Canvas(W_, H_)
    y0 = 370
    xS = 330
    xA = xS + n * Sc + 400
    cur = ORDER[k - 1] if 1 <= k <= n else None
    fin = k > n
    done = done_rows(min(k, n))
    qwords(c, xS, y0, cur)
    u.mat(c, xS, y0, u.S, Sc, u.fS, fs=15)
    u.words_top(c, xS, y0 - 22, Sc, color=PALE, fs=20)
    u.name(c, xS + n * Sc / 2, y0 - 205, r"$\mathbf{S}$")
    xa0, xa1, ym = xS + n * Sc + 30, xA - 30, y0 + n * Sc / 2
    u.arrow(c, (xa0, ym), (xa1, ym), lw=3.4)
    c.text((xa0 + xa1) / 2, ym - 120, r"$\div \sqrt{d_k}$", fs=28, color=PURPLE)
    c.text((xa0 + xa1) / 2, ym - 45, r"$\mathrm{softmax}_j$", fs=28, color=PURPLE)
    c.text((xa0 + xa1) / 2, ym + 40, "along each row", fs=18, color=GREYTXT)
    u.mat(c, xA, y0, u.A, Sc, u.fA, show=lambda i, j: i in done, dec=2, fs=14,
          glowc=u.PLUM if done else None)
    u.words_top(c, xA, y0 - 22, Sc, color=PALE, fs=20)
    u.name(c, xA + n * Sc / 2, y0 - 205, r"$\mathbf{A}$", color=u.PLUM)
    for i in done:
        if not fin:
            c.text(xA + n * Sc + 18, y0 + (i + .5) * Sc, r"$\Sigma = 1$", fs=18, color=PURPLE, ha="left")
    if cur is not None:
        u.box(c, xS, y0 + cur * Sc, 1, n, Sc, color=u.INK, lw=4.5)
        tint(c, xA, y0 + cur * Sc, n * Sc, Sc, u.PLUM)
        u.box(c, xA, y0 + cur * Sc, 1, n, Sc, color=u.PLUM, lw=5)
    if fin:
        yb = y0 + n * Sc + 18
        v5.brace(c, xA + 4, xA + n * Sc - 4, yb, h=30)
        v5.chain(c, xA + n * Sc / 2, yb + 76, [("weights", PURPLE), (" of every ", GREYTXT), ("query", u.BLUE),
                 (" over every ", GREYTXT), ("key", u.OCHRE), (": each row sums to 1", GREYTXT)], fs=19,
                 ha="center", va="center")
        u.dims(c, xA + n * Sc / 2, yb + 130, r"$n \times n$")
        u.dims(c, xS + n * Sc / 2, y0 + n * Sc + 50, r"$n \times n$")
        v5.chain(c, xA + n * Sc / 2, yb + 200, [(r"$\mathbf{A} = $", u.DARK),
                 (r"$\mathrm{softmax}(\mathbf{S} / \sqrt{d_k})$", PURPLE)], fs=26, ha="center", va="center")
    if ban:                                              # overlay (layout unchanged): 'ban' in row it
        tint(c, xA + BAN * Sc, y0 + IT * Sc, Sc, Sc, u.PLUM)
        u.box(c, xA + BAN * Sc, y0 + IT * Sc, 1, 1, Sc, color=u.PLUM, lw=5)
        xt, yt = xS + n * Sc - 40, y0 + n * Sc + 165          # small grey note under S, right-aligned at xt
        c.ax.add_patch(FancyArrowPatch((xt + 14, yt - 18), (xA + BAN * Sc + 6, y0 + (IT + 1) * Sc - 6),
                                       arrowstyle="-|>", mutation_scale=16, lw=1.6, ls=(0, (2, 3)), color=PURPLE,
                                       alpha=0.8, shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=-0.4", zorder=8))
        c.text(xt, yt - 16, "row it: the same weights as before,", fs=15, color="#a0a0a0", ha="right",
               va="center", z=8)
        c.text(xt, yt + 16, "ban still by far the largest (0.52)", fs=15, color="#a0a0a0", ha="right",
               va="center", z=8)
    u.save(c, stem, W_, H_)


def blend(k, stem):
    W_, H_ = 2420, 1340
    c = u.Canvas(W_, H_)
    y0 = 440
    xA = 330
    xV = xA + n * Sc + 130
    xZ = xV + dk * Sc + 300
    cur = ORDER[k - 1] if 1 <= k <= n else None
    fin = k > n
    done = done_rows(min(k, n))
    qwords(c, xA, y0, cur)
    u.mat(c, xA, y0, u.A, Sc, u.fA, dec=2, fs=14, glowc=u.PLUM)
    u.words_top(c, xA, y0 - 22, Sc, color=PALE, fs=20)
    u.name(c, xA + n * Sc / 2, y0 - 205, r"$\mathbf{A}$", color=u.PLUM)
    c.text(xA + n * Sc + 65, y0 + n * Sc / 2, r"$\times$", fs=34, color=u.DARK)
    u.mat(c, xV, y0, u.V, Sc, u.fV, fs=15, glowc=u.TEAL)
    u.name(c, xV + dk * Sc / 2, y0 - 60, r"$\mathbf{V}$", color=u.TEAL)
    for j in range(n):
        c.text(xV + dk * Sc + 16, y0 + (j + .5) * Sc, u.it(u.SENT[j]), fs=19, color=PALETEAL, ha="left")
    c.text(xZ - 80, y0 + n * Sc / 2, r"$=$", fs=34, color=u.DARK)
    u.mat(c, xZ, y0, u.Z, Sc, u.fZ, show=lambda i, j: i in done, dec=2, fs=12)
    u.name(c, xZ + dk * Sc / 2, y0 - 60, r"$\mathbf{Z}$")
    if cur is not None:
        tint(c, xA, y0 + cur * Sc, n * Sc, Sc, u.PLUM)
        u.box(c, xA, y0 + cur * Sc, 1, n, Sc, color=u.PLUM, lw=5)
        u.box(c, xZ, y0 + cur * Sc, 1, dk, Sc, color=u.INK, lw=4.5)
        rowlabel(c, xZ + dk * Sc, y0, cur)
    if fin:
        v5.brace(c, xZ + 4, xZ + dk * Sc - 4, y0 - 110, h=-28)
        v5.chain(c, xZ + dk * Sc / 2, y0 - 170, [("contextual representations", u.INK),
                 (" of every token", GREYTXT)], fs=19, ha="center", va="center")
        yb = y0 + n * Sc + 18
        v5.brace(c, xZ + 4, xZ + dk * Sc - 4, yb, h=30)
        v5.chain(c, xZ + dk * Sc / 2, yb + 76, [("every ", GREYTXT), ("value", u.TEAL), (", times its ", GREYTXT),
                 ("weight", PURPLE), (", summed, for every token", GREYTXT)], fs=18, ha="center", va="center")
        u.dims(c, xZ + dk * Sc / 2, yb + 165, r"$n \times d_v$")
        u.dims(c, xA + n * Sc / 2, y0 + n * Sc + 50, r"$n \times n$")
        u.dims(c, xV + dk * Sc / 2, y0 + n * Sc + 50, r"$n \times d_v$")
        c.text(xZ + dk * Sc / 2, yb + 230, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$", fs=26, color=u.DARK)
    u.save(c, stem, W_, H_)


def run(fn, tag, extra=()):
    stems, dur = [], []
    for k in range(n + 2):
        stem = f"d2-s6-c-all-{tag}-{k:02d}"
        fn(k, stem)
        stems.append(stem)
        dur.append(2000 if k == 0 else 3000 if k == 1 else 5000 if k == n + 1 else 900)
    for e in extra:                                   # overlay frames after the final
        stem = f"d2-s6-c-all-{tag}-{len(stems):02d}"
        fn(n + 1, stem, **e)
        stems.append(stem)
        dur.append(6000)
    shutil.copy(os.path.join(HERE, f"{stems[-1]}.png"), os.path.join(HERE, f"d2-s6-c-all-{tag}-final.png"))
    frames = []
    for s in stems:
        im = Image.open(os.path.join(HERE, f"{s}.png")).convert("RGB")
        im = im.resize((1700, round(im.height * 1700 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(os.path.join(HERE, f"d2-s6-c-all-{tag}.gif"), save_all=True, append_images=frames[1:],
                   duration=dur, loop=0, optimize=True)


if __name__ == "__main__":
    run(score, "score")
    run(weights, "weights", extra=({"ban": True},))
    run(blend, "blend")
