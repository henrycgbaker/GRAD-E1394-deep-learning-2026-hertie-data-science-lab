"""d2-s5-batching-matrices: the same batching story as d2-s5-batching, drawn with each sequence as its matrix
X^(i) (one token embedding per row) so the batch is visibly a 3-D tensor. One click per frame:
  -1  three sequences as matrices X^(1..3), one row per token (T_i x d): 5, 4 and 3 rows
  -2  padded to one T: hatched <pad> rows; every matrix is now T x d
  -3  stacked into one batch: a tensor with its three dimensions on its sides (d across, T down, N in depth)
  -4  + the mask, N x T, beside it: one entry per (sequence, position); a pad row of X^(3) and its 0 in the
      mask outlined in ochre, so the reader sees where the mask fits
  -5  + the padded rows greyed out in the stack: what the model and the loss ignore
d2-s5-batching-matrices.gif plays them; d2-s5-batching-matrices.png = frame 5. Same sentences and greys as
d2-s5-corpus-to-batch. Colours: data grey, padding hatched, the mask-to-row link ochre (a selection)."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, tint, W, snap, write_gif

NAME = "d2-s5-batching-matrices"
SENTS = [["the", "court", "overturned", "the", "ban"], ["the", "minister", "resigned", "unexpectedly"],
         ["the", "court", "ruled"]]
N, T, D = 3, 5, 6
S = 46
CW, CH = 2300, 640
rng = np.random.default_rng(4)
EMB = {}


def emb(w):
    if w not in EMB:
        EMB[w] = rng.uniform(-1, 1, D)
    return EMB[w]


def matrix(c, x, y, s, pad, z=3, faded=False, words=True, hi=None):
    sent = SENTS[s]
    rows = len(sent) + pad
    for t in range(rows):
        if t < len(sent):
            for j, v in enumerate(emb(sent[t])):
                g = 0.88 - 0.55 * abs(v)
                c.ax.add_patch(Rectangle((x + j * S, y + t * S), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.0,
                                         zorder=z))
            if words:
                c.text(x - 12, y + (t + .5) * S, W(sent[t], it=True), fs=20, ha="right", color=INK)
        else:
            c.ax.add_patch(Rectangle((x, y + t * S), D * S, S, fc="#d4d4d4" if faded else "white", ec="#9a9a9a",
                                     lw=1.2, hatch="///", zorder=z))
            if words:
                c.text(x - 12, y + (t + .5) * S, r"$\langle\mathrm{pad}\rangle$", fs=20, ha="right", color=MUTED)
    c.ax.add_patch(Rectangle((x, y), D * S, rows * S, fc="none", ec=INK, lw=2.4, zorder=z + .5))
    if hi is not None:
        c.ax.add_patch(Rectangle((x - 4, y + hi * S - 4), D * S + 8, S + 8, fc="none", ec=OCHRE, lw=4.5, zorder=z + .8))
    return rows


def side_by_side(c, k):
    xs = [330, 960, 1590]
    y0 = 190
    for s in range(N):
        pad = T - len(SENTS[s]) if k >= 2 else 0
        rows = matrix(c, xs[s], y0, s, pad)
        c.text(xs[s] + D * S / 2, y0 - 46, rf"$\mathbf{{X}}^{{({s + 1})}}$", fs=26)
        dims = rf"$T_{s + 1} \times d = {len(SENTS[s])} \times d$" if k == 1 else r"$T \times d$"
        c.text(xs[s] + D * S / 2, y0 + rows * S + 36, dims, fs=20, color=MUTED)


def stack(c, k):
    bx, by, ox, oy = 600, 290, 90, -70
    for s in reversed(range(N)):                       # sequence 1 in front
        x, y = bx + s * ox, by + s * oy
        z = 3 + 2 * (N - s)
        c.ax.add_patch(Rectangle((x, y), D * S, T * S, fc="white", ec="none", zorder=z - .1))
        matrix(c, x, y, s, T - len(SENTS[s]), z=z, faded=(k >= 5), words=(s == 0),
               hi=(3 if (k >= 4 and s == 2) else None))
    # dimensions on the sides
    c.text(bx + D * S / 2, by + T * S + 34, r"$d$", fs=24, color=INK)
    c.ax.add_patch(FancyArrowPatch((bx, by + T * S + 14), (bx + D * S, by + T * S + 14), arrowstyle="<->",
                                   mutation_scale=16, lw=1.8, color=MUTED, zorder=1))
    c.ax.add_patch(FancyArrowPatch((bx - 300, by), (bx - 300, by + T * S), arrowstyle="<->", mutation_scale=16,
                                   lw=1.8, color=MUTED, zorder=1))
    c.text(bx - 320, by + T * S / 2, r"$T$", fs=24, ha="right", color=INK)
    x2, y2 = bx - 16, by - 16
    c.ax.add_patch(FancyArrowPatch((x2, y2), (x2 + (N - 1) * ox, y2 + (N - 1) * oy), arrowstyle="<->",
                                   mutation_scale=16, lw=1.8, color=MUTED, zorder=1))
    c.text(x2 + (N - 1) * ox / 2 - 22, y2 + (N - 1) * oy / 2 - 16, r"$N$", fs=24, ha="right", color=INK)
    c.text(bx + D * S / 2 + ox, by + (N - 1) * oy - 70, r"$\mathrm{batch}\ \ (N,\ T,\ d)$", fs=26, color=INK)
    if k >= 4:                                         # the mask, N x T
        mx, my, ms = 1420, 230, 56
        c.text(mx + T * ms / 2, my - 44, W("mask"), fs=24, color=INK)
        for s in range(N):
            c.text(mx - 16, my + (s + .5) * ms, rf"$\mathrm{{seq}}\ {s + 1}$", fs=17, ha="right", color=MUTED)
            for t in range(T):
                real = t < len(SENTS[s])
                c.ax.add_patch(Rectangle((mx + t * ms, my + s * ms), ms, ms, fc="#ececec" if real else "white",
                                         ec="#9a9a9a", lw=1.2, zorder=3))
                c.text(mx + t * ms + ms / 2, my + s * ms + ms / 2, rf"${int(real)}$", fs=20,
                       color=INK if real else MUTED)
        for t in range(T):
            c.text(mx + (t + .5) * ms, my + N * ms + 24, rf"${t + 1}$", fs=16, color=MUTED)
        c.text(mx + T * ms / 2, my + N * ms + 60, r"$N \times T\ \ (\mathrm{position}\ t \rightarrow)$", fs=19,
               color=MUTED)
        c.ax.add_patch(Rectangle((mx + 3 * ms - 4, my + 2 * ms - 4), ms + 8, ms + 8, fc="none", ec=OCHRE, lw=4.5,
                                 zorder=5))
        c.text(mx + T * ms + 30, my + 2.5 * ms, r"$\mathrm{seq\ 3,\ position\ 4:\ padding}$", fs=18, ha="left",
               color=OCHRE)
    if k >= 5:
        c.text(1420 + T * 56 / 2, 560, W("pad rows: ignored by the model and the loss"), fs=20, color=INK)


def draw(k):
    c = Canvas(CW, CH)
    if k <= 2:
        side_by_side(c, k)
    else:
        stack(c, k)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4, 5)]
    draw(5).save(NAME, OUT)
    write_gif(frames, [2400, 2400, 2800, 3000, 4500], f"{NAME}.gif")
