"""d2-s5-batching: how a batch of text is built and read, the S5 slide 'Batches'. Three sentences (the running
examples), each token a row vector of d = 8 shaded cells; one click per frame:
  -1  three sequences of different length: T_1 = 5, T_2 = 4, T_3 = 3
  -2  padded to one T (the longest): <pad> blocks hatched; now a batch, a tensor (N, T, d)
  -3  + the mask (N x T): 1 for a real token, 0 for padding
  -4  + one position t highlighted: the column X_t (N x d), one token from every sequence; a recurrent layer
      reads the batch one column per step, all N sequences at once; the rows never mix
  -5  + the loss row under each sentence: one term per real token, the pad positions crossed out (mask = 0);
      the loss is the mean over the real tokens only
d2-s5-batching.gif plays them; d2-s5-batching.png = frame 5. No sentences of explanation inside the figure.
Colours: data grey, padding hatched (no data), the selected column ochre (a selection), masked loss terms muted."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, tint, W, snap, write_gif

NAME = "d2-s5-batching"
SENTS = [["the", "court", "overturned", "the", "ban"], ["the", "minister", "resigned", "unexpectedly"],
         ["the", "court", "ruled"]]
N, T, D = 3, 5, 8
S = 22
BW = D * S
GAP = 40
X0, Y0, RH = 330, 160, 190
rng = np.random.default_rng(4)
EMB = {}


def emb(w):
    if w not in EMB:
        EMB[w] = rng.uniform(-1, 1, D)
    return EMB[w]


def bx(t):
    return X0 + t * (BW + GAP)


def block(c, t, y, w):
    x = bx(t)
    if w is None:
        c.ax.add_patch(Rectangle((x, y), BW, S, fc="white", ec="#9a9a9a", lw=1.4, hatch="///", zorder=2))
        c.text(x + BW / 2, y + S + 28, r"$\langle\mathrm{pad}\rangle$", fs=19, color=MUTED)
        return
    for j, v in enumerate(emb(w)):
        g = 0.88 - 0.55 * abs(v)
        c.ax.add_patch(Rectangle((x + j * S, y), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.0, zorder=2))
    c.ax.add_patch(Rectangle((x, y), BW, S, fc="none", ec=INK, lw=1.6, zorder=3))
    c.text(x + BW / 2, y + S + 28, W(w, it=True), fs=20, color=INK)


def draw(k):
    CW = bx(T) + 640
    c = Canvas(CW, Y0 + 3 * RH + 110)
    for t in range(T):
        c.text(bx(t) + BW / 2, Y0 - 58, rf"$t = {t + 1}$", fs=20, color=MUTED)
    for i, sent in enumerate(SENTS):
        y = Y0 + i * RH
        c.text(X0 - 40, y + S / 2, rf"$\mathrm{{sequence}}\ {i + 1}$", fs=20, ha="right", color=INK)
        if k == 1:
            c.text(X0 - 40, y + S / 2 + 34, rf"$T_{i + 1} = {len(sent)}$", fs=18, ha="right", color=MUTED)
        for t in range(T):
            if t < len(sent):
                block(c, t, y, sent[t])
            elif k >= 2:
                block(c, t, y, None)
        if k >= 5:                                     # one loss term per position; pads crossed out
            for t in range(T):
                x, yl = bx(t) + BW / 2, y + S + 74
                if t < len(sent):
                    c.text(x, yl, rf"$\ell_{{{i + 1},{t + 1}}}$", fs=19, color=INK)
                else:
                    c.text(x, yl, rf"$\ell_{{{i + 1},{t + 1}}}$", fs=19, color="#c0c0c0")
                    c.ax.plot([x - 24, x + 24], [yl - 12, yl + 12], color="#9a9a9a", lw=2, zorder=4)
    xr = bx(T) - GAP + 40                              # right-hand side: shape, then mask
    if k >= 2:
        ytop, ybot = Y0 - 10, Y0 + 2 * RH + S + 10
        c.ax.plot([xr, xr + 14, xr + 14, xr], [ytop, ytop, ybot, ybot], color=MUTED, lw=2)
        c.text(xr + 30, (ytop + ybot) / 2 - 20, r"$(N,\ T,\ d)$", fs=24, ha="left", color=INK)
        c.text(xr + 30, (ytop + ybot) / 2 + 20, W("one batch"), fs=18, ha="left", color=MUTED)
    if k >= 3:
        mx, ms = xr + 300, 40
        my = Y0 - 10
        c.text(mx + T * ms / 2, my - 40, W("mask"), fs=22, color=INK)
        for i, sent in enumerate(SENTS):
            for t in range(T):
                real = t < len(sent)
                c.ax.add_patch(Rectangle((mx + t * ms, my + i * ms), ms, ms, fc="#ececec" if real else "white",
                                         ec="#9a9a9a", lw=1.2, zorder=3))
                c.text(mx + t * ms + ms / 2, my + i * ms + ms / 2, rf"${int(real)}$", fs=19,
                       color=INK if real else MUTED)
        c.text(mx + T * ms / 2, my + N * ms + 30, r"$N \times T$", fs=19, color=MUTED)
    if k >= 4:                                         # step t = 2: one column, all sequences
        t = 1
        x = bx(t) - 14
        c.ax.add_patch(Rectangle((x, Y0 - 20), BW + 28, 2 * RH + S + 80, fc=tint(OCHRE, 0.15), ec=OCHRE, lw=4,
                                 zorder=1))
        c.text(x + (BW + 28) / 2, Y0 - 100, r"$\mathbf{X}_t\ \ (N \times d)$", fs=22, color=OCHRE)
    # the loss line is drawn (invisibly before frame 5) in every frame, so all frames share one canvas
    c.text((X0 + bx(T)) / 2, Y0 + 3 * RH + 60,
           r"$\mathrm{loss} = \mathrm{mean\ over\ real\ tokens}\ (\mathrm{mask} = 1)$", fs=21, color=INK,
           alpha=1 if k >= 5 else 0)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4, 5)]
    draw(5).save(NAME, OUT)
    write_gif(frames, [2200, 2400, 2400, 2600, 4500], f"{NAME}.gif")
