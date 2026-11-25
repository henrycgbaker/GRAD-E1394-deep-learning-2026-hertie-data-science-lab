"""d2-s5-corpus-to-batch: from a corpus to a batch, the S5 slide 'From a corpus to a batch'. The stages run top to
bottom, one per click, level with the slide's descending bullets (corpus, sequences, observations, batches):
  -1  corpus: running text (speeches, rulings, posts), one stream
  -2  + sequences: the stream cut into pieces (here: sentences), boxed in the corpus and pulled out below; each has
      its own length T (5, 4, 3)
  -3  + observations: each sequence -> ids -> X, a T x d matrix (grey cells: data); T differs per sequence
  -4  + batch: the N sequences stacked into one (N, T, d) tensor, the short ones padded (hatched <pad> rows)
  -5  + the mask (N x T): 1 for a real token, 0 for padding (the slide's 'lengths differ' click)
d2-s5-corpus-to-batch.gif plays them; d2-s5-corpus-to-batch.png = frame 5. Same three sentences and the same
<pad> hatching as d2-s5-padding. No sentences of explanation inside the figure: the slide text carries them.
Colours: all data, so ink and greys; the cut-out sequences are marked with a muted ochre window (selection)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, tint, W, arr, snap, write_gif
from c3_style import block, GRID, FRAME

NAME = "d2-s5-corpus-to-batch"
SENTS = [["the", "court", "overturned", "the", "ban"], ["the", "minister", "resigned", "unexpectedly"],
         ["the", "court", "ruled"]]
N, T, D = 3, 5, 6
CW, CH = 1620, 1580
FS = 24
XL = 40                                      # row labels (left)
X0 = 400                                     # content, left edge
Y_COR, Y_SEQ, Y_OBS, Y_BAT = 70, 520, 860, 1190
WIN = OCHRE
GREY_ARR = "#9a9a9a"
rng = np.random.default_rng(4)
EMB = {}


def emb(w):
    if w not in EMB:
        EMB[w] = rng.uniform(-1, 1, D)
    return EMB[w]


def ext(c, t):
    """Data-coordinate (x0, x1) of a drawn text."""
    r = c.fig.canvas.get_renderer()
    bb = t.get_window_extent(r).transformed(c.ax.transData.inverted())
    return bb.x0, bb.x1


def txt(c, x, y, s, fs=24, color=INK, z=7):
    """Left-aligned text that returns its artist (Canvas.text returns None)."""
    return c.ax.text(x, y, s, fontsize=fs, color=color, ha="left", va="center", zorder=z)


def window(c, x0, x1, y, h=50, z=0.5):
    c.ax.add_patch(FancyBboxPatch((x0 - 10, y - h / 2), x1 - x0 + 20, h, boxstyle="round,pad=0,rounding_size=10",
                                  fc=tint(WIN, 0.18), ec=WIN, lw=2.6, zorder=z))


def label(c, y, s, on=True):
    c.text(XL, y, W(s), fs=26, ha="left", color=INK if on else "#c8c8c8")


def matrix(c, x, y, rows, s, pad=0, S=34, z=3):
    """C3 (c3_style): the real rows a grey data block; pad rows hatched; one frame round the whole."""
    block(c, x, y, np.array([emb(SENTS[s][t]) for t in range(rows)]), S=S, scale=1.0, z=z)
    for t in range(rows, rows + pad):
        c.ax.add_patch(Rectangle((x, y + t * S), D * S, S, fc="white", ec=GRID, lw=1.6, hatch="///", zorder=z))
    c.ax.add_patch(Rectangle((x, y), D * S, (rows + pad) * S, fc="none", ec=FRAME, lw=1.9, zorder=z + 2.5,
                             joinstyle="miter"))


def draw(k):
    c = Canvas(CW, CH)
    for i, (y, s) in enumerate([(Y_COR + 40, "corpus"), (Y_SEQ + 60, "sequences"), (Y_OBS + 90, "observations"),
                                (Y_BAT + 150, "batch")]):
        if k >= i + 1:
            label(c, y, s)
    # ---- 1 corpus: running text, the three sentences inside it
    lines = [(None, "… parliament debated the budget."), (0, "."), (1, "."), (2, ". the senate …"),
             (None, "a post replied …")]
    yl = [Y_COR + i * 62 for i in range(len(lines))]
    c.ax.add_patch(FancyBboxPatch((X0 - 24, Y_COR - 40), 1080, len(lines) * 62 + 20,
                                  boxstyle="round,pad=0,rounding_size=14", fc="#f7f7f7", ec="#9a9a9a", lw=2.4, zorder=0.2))
    spans = {}
    for (s, rest), y in zip(lines, yl):
        if s is None:
            c.text(X0, y, W(rest, it=True), fs=FS, ha="left", color=INK)
            continue
        t = txt(c, X0, y, W(" ".join(SENTS[s]), it=True), fs=FS)
        a, b = ext(c, t)
        spans[s] = (a, b, y)
        c.text(b + 4, y, W(rest, it=True) if rest != "." else r"$.$", fs=FS, ha="left", color=INK)
    if k >= 2:
        for s, (a, b, y) in spans.items():
            window(c, a, b, y)
    # ---- 2 sequences: pulled out, one per row, with their length T
    ys = [Y_SEQ + i * 62 for i in range(N)]
    if k >= 2:
        arr(c, (X0 + 500, Y_COR + 5 * 62 - 10), (X0 + 500, Y_SEQ - 40), color=GREY_ARR, lw=2.6, head=20)
        for s in range(N):
            t = txt(c, X0, ys[s], W(" ".join(SENTS[s]), it=True), fs=FS, z=3)
            a, b = ext(c, t)
            window(c, a, b, ys[s], z=1)
            c.text(b + 34, ys[s], rf"$T_{s + 1} = {len(SENTS[s])}$", fs=22, ha="left", color=MUTED)
    # ---- 3 observations: X per sequence, T x d, side by side
    S = 34
    xo = [X0, X0 + 360, X0 + 720]
    if k >= 3:
        arr(c, (X0 + 500, Y_SEQ + 2 * 62 + 34), (X0 + 500, Y_OBS - 16), color=GREY_ARR, lw=2.6, head=20)
        for s in range(N):
            rows = len(SENTS[s])
            matrix(c, xo[s], Y_OBS, rows, s)
            yc = Y_OBS + rows * S / 2
            c.text(xo[s] + D * S + 18, yc - 46, rf"$\mathbf{{X}}^{{({s + 1})}}$", fs=26, ha="left")
            c.text(xo[s] + D * S + 18, yc + 10, rf"$T_{s + 1} \times d$", fs=20, ha="left", color=MUTED)
            c.text(xo[s] + D * S + 18, yc + 50, rf"${rows} \times d$", fs=20, ha="left", color=MUTED)
    # ---- 4 batch: stacked and padded to one T
    bx, by, offx, offy = X0 + 40, Y_BAT + 100, 70, 46
    if k >= 4:
        arr(c, (X0 + 500, Y_OBS + 5 * S + 20), (X0 + 500, Y_BAT - 10), color=GREY_ARR, lw=2.6, head=20)
        for s in reversed(range(N)):                     # sequence 1 in front
            x, y = bx + s * offx, by - s * offy
            z = 3 + 4 * (N - s)                            # each layer above the one behind it (C3 frame at z + 2.5)
            c.ax.add_patch(Rectangle((x, y), D * S, T * S, fc="white", ec="none", zorder=z - 0.1))
            matrix(c, x, y, len(SENTS[s]), s, pad=T - len(SENTS[s]), z=z)
        xt = bx + D * S + 2 * offx + 40
        c.text(xt, by + 30, r"$(N,\ T,\ d)$", fs=28, ha="left", color=INK)
        c.text(xt, by + 80, W("padded to one T"), fs=20, ha="left", color=MUTED)
    # ---- 5 the mask
    if k >= 5:
        mx, my, ms = X0 + 850, by - 10, 40
        c.text(mx + T * ms / 2, my - 34, W("mask"), fs=24, color=INK)
        M = np.array([[1.0 if t < len(SENTS[s]) else 0.0 for t in range(T)] for s in range(N)])
        block(c, mx, my, M, S=ms, prob=True, z=3)                   # C3: the mask is data (0/1), grey
        for s in range(N):
            for t in range(T):
                real = t < len(SENTS[s])
                c.text(mx + t * ms + ms / 2, my + s * ms + ms / 2, rf"${int(real)}$", fs=20,
                       color=INK if real else MUTED, z=8)
        c.text(mx + T * ms / 2, my + N * ms + 32, r"$N \times T$", fs=20, color=MUTED)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4, 5)]
    draw(5).save(NAME, OUT)
    write_gif(frames, [2200, 2400, 2400, 2600, 4500], f"{NAME}.gif")
