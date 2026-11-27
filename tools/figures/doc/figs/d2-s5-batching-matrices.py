"""d2-s5-batching-matrices: the same batching story as d2-s5-batching, drawn with each sequence as its matrix
X^(i) (one token embedding per row) so the batch is visibly a 3-D tensor. One click per frame:
  -1  three sequences as matrices X^(1..3), one row per token (T_i x d): 5, 4 and 3 rows
  -2  padded to one T: hatched <pad> rows; every matrix is now T x d
  -3  stacked into one batch: a tensor with its three dimensions on its sides (d across, T down, N in depth)
  -4  each sequence outlined in its own colour (ochre, teal, plum; this frame only), X^(i) in a legend: N separate,
      independent observations, as the rows of a table are
  -5  T highlighted in orange, with the first slice X^(1) framed in orange and its words orange (sequence colours
      off): the dependency runs along T, inside each sequence
  -6  the padding highlighted: a yellow overlay on every <pad> row, what 'one shape' costs
  -7  + the mask, N x T, beside it: one entry per (sequence, position); each pad row in the stack and its 0 in the mask share one colour (terracotta, rose, navy), so the
      reader sees where the mask fits
  -8  + the padded rows greyed out in the stack: what the model and the loss ignore
d2-s5-batching-matrices.gif plays them; d2-s5-batching-matrices.png = frame 5. Same sentences and greys as
d2-s5-corpus-to-batch. Colours: data grey, padding hatched, one colour per sequence, T in the position colour."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, TEAL, SAGE, TERRA, PLUM, BLUE, tint, W, snap, write_gif
from c3_style import block, GRID, FRAME
TCOL = TERRA                                          # frame 5: T, the first slice and its words (orange)
SEQ_COL = [OCHRE, TEAL, PLUM]                         # teal and sage were too close
PADY = "#f2dc6b"                                      # the padding overlay (yellow)
PADCOL = {(1, 4): TERRA, (2, 3): "#d07a9a", (2, 4): "#2b4a73"}   # (sequence, position) of each pad row: its own colour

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


def matrix(c, x, y, s, pad, z=3, faded=False, words=True, hi=None, ec=INK, lw=2.4, hic=OCHRE, pady=False, padmap=False, wcol=INK):
    sent = SENTS[s]
    rows = len(sent) + pad
    block(c, x, y, np.array([emb(w) for w in sent]), S=S, scale=1.0, z=z)     # C3: grey data rows
    for t in range(rows):
        if t < len(sent):
            if words:
                c.text(x - 12, y + (t + .5) * S, W(sent[t], it=True), fs=20, ha="right", color=wcol)
        else:
            c.ax.add_patch(Rectangle((x, y + t * S), D * S, S, fc="#d4d4d4" if faded else "white", ec=GRID,
                                     lw=1.6, hatch="///", zorder=z))
            if pady:
                c.ax.add_patch(Rectangle((x, y + t * S), D * S, S, fc=PADY, ec="none", alpha=0.6, zorder=z + .2))
            if padmap and (s, t) in PADCOL:
                pc = PADCOL[(s, t)]
                c.ax.add_patch(Rectangle((x, y + t * S), D * S, S, fc=tint(pc, 0.45), ec="none", alpha=0.8,
                                         zorder=z + .2))
                c.ax.add_patch(Rectangle((x + 2, y + t * S + 2), D * S - 4, S - 4, fc="none", ec=pc, lw=3.6,
                                         zorder=z + .9))
            if words:
                c.text(x - 12, y + (t + .5) * S, r"$\langle\mathrm{pad}\rangle$", fs=20, ha="right", color=MUTED)
    if ec == INK and lw == 2.4:                       # the plain C3 frame; coloured frames are key-idea boxes
        ec, lw = FRAME, 1.9
    c.ax.add_patch(Rectangle((x, y), D * S, rows * S, fc="none", ec=ec, lw=lw, zorder=z + 2.6, joinstyle="miter"))
    if hi is not None:
        c.ax.add_patch(Rectangle((x - 4, y + hi * S - 4), D * S + 8, S + 8, fc="none", ec=hic, lw=4.5, zorder=z + 2.8))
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
        z = 3 + 4 * (N - s)                            # C3 block draws its frame at z + 2: leave room per layer
        c.ax.add_patch(Rectangle((x, y), D * S, T * S, fc="white", ec="none", zorder=z - .1))
        col = k == 4                                   # sequence colours on frame 4 only; each frame shows one idea
        tcol = k == 5 and s == 0                       # frame 5: the first slice, its words and T in orange
        matrix(c, x, y, s, T - len(SENTS[s]), z=z, faded=(k >= 8), words=(s == 0),
               hi=None, ec=SEQ_COL[s] if col else (TCOL if tcol else INK), lw=4.2 if (col or tcol) else 2.4,
               hic=SEQ_COL[2], pady=(k == 6), padmap=(k >= 7), wcol=TCOL if tcol else INK)
        if col:                                        # a legend to the right of the stack, one line per sequence
            c.text(bx + D * S + (N - 1) * ox + 60, by + (N - 1) * oy + 40 + s * 52,
                   rf"$\mathbf{{X}}^{{({s + 1})}}$", fs=23, ha="left", color=SEQ_COL[s])
    # dimensions on the sides
    c.text(bx + D * S / 2, by + T * S + 34, r"$d$", fs=24, color=INK)
    c.ax.add_patch(FancyArrowPatch((bx, by + T * S + 14), (bx + D * S, by + T * S + 14), arrowstyle="<->",
                                   mutation_scale=16, lw=1.8, color=MUTED, zorder=1))
    hot = k == 5
    c.ax.add_patch(FancyArrowPatch((bx - 300, by), (bx - 300, by + T * S), arrowstyle="<->",
                                   mutation_scale=22 if hot else 16, lw=4.0 if hot else 1.8,
                                   color=TCOL if hot else MUTED, zorder=1))
    c.text(bx - 320, by + T * S / 2, r"$T$", fs=30 if hot else 24, ha="right", color=TCOL if hot else INK)
    x2, y2 = bx - 16, by - 16
    c.ax.add_patch(FancyArrowPatch((x2, y2), (x2 + (N - 1) * ox, y2 + (N - 1) * oy), arrowstyle="<->",
                                   mutation_scale=16, lw=1.8, color=MUTED, zorder=1))
    c.text(x2 + (N - 1) * ox / 2 - 22, y2 + (N - 1) * oy / 2 - 16, r"$N$", fs=24, ha="right", color=INK)
    c.text(bx + D * S / 2 + ox, by + (N - 1) * oy - 70, r"$\mathrm{batch}\ \ (N,\ T,\ d)$", fs=26, color=INK)
    if k >= 7:                                         # the mask, N x T
        mx, my, ms = 1420, 230, 56
        c.text(mx + T * ms / 2, my - 44, W("mask"), fs=24, color=INK)
        M = np.array([[1.0 if t < len(SENTS[s]) else 0.0 for t in range(T)] for s in range(N)])
        block(c, mx, my, M, S=ms, prob=True, z=3)                  # C3: the mask is data (0/1), grey
        for s in range(N):
            c.text(mx - 16, my + (s + .5) * ms, rf"$\mathrm{{seq}}\ {s + 1}$", fs=17, ha="right", color=MUTED)
            for t in range(T):
                real = t < len(SENTS[s])
                if not real:                               # each 0 tinted in its pad row's colour, as before
                    c.ax.add_patch(Rectangle((mx + t * ms + 1, my + s * ms + 1), ms - 2, ms - 2,
                                             fc=tint(PADCOL[(s, t)], 0.45), ec="none", zorder=3.5))
                    c.ax.add_patch(Rectangle((mx + t * ms + 2, my + s * ms + 2), ms - 4, ms - 4, fc="none",
                                             ec=PADCOL[(s, t)], lw=3.6, zorder=6))
                c.text(mx + t * ms + ms / 2, my + s * ms + ms / 2, rf"${int(real)}$", fs=20,
                       color=INK if real else MUTED, z=8)
        for t in range(T):
            c.text(mx + (t + .5) * ms, my + N * ms + 24, rf"${t + 1}$", fs=16, color=MUTED)
        c.text(mx + T * ms / 2, my + N * ms + 60, r"$N \times T\ \ (\mathrm{position}\ t \rightarrow)$", fs=19,
               color=MUTED)
        c.text(mx + T * ms + 30, my + 1.5 * ms, W("each 0 is one pad row,"), fs=18, ha="left", color=MUTED)
        c.text(mx + T * ms + 30, my + 2.1 * ms, W("in the same colour"), fs=18, ha="left", color=MUTED)
    if k >= 8:
        c.text(1420 + T * 56 / 2, 560, W("pad rows: ignored by the model and the loss"), fs=20, color=INK)


def draw(k):
    c = Canvas(CW, CH)
    if k <= 2:
        side_by_side(c, k)
    else:
        stack(c, k)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4, 5, 6, 7, 8)]
    draw(8).save(NAME, OUT)
    write_gif(frames, [2400, 2400, 2800, 2800, 2800, 2800, 3000, 4500], f"{NAME}.gif")
