"""d2-s5-padding: a batch of sequences of different length, padded, and read one step at a time.
Three sentences (the running examples) as rows of token vectors (d = 8 cells each, shaded):
  -1  three sequences of different length T: 5, 4, 3 tokens
  -2  padded to the longest (T = 5) with <pad> cells (hatched), and the mask beside them (1 real, 0 pad)
  -3  step t = 2: the column X_t (one token from every sentence, n x d) is what the RNN reads at this step;
      the rows never mix
No sentences inside the figure."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_common import Canvas, OUT, MUTED, INK, ACT

NAME = "d2-s5-padding"
SENTS = [["the", "court", "overturned", "the", "ban"], ["the", "minister", "resigned", "unexpectedly"],
         ["the", "court", "ruled"]]
D, T = 8, 5
S = 20
BW = D * S                                # one token block
GAP = 34
X0, Y0, RH = 330, 120, 150                # first block, first row, row pitch
rng = np.random.default_rng(4)
EMB = {}


def emb(w):
    if w not in EMB:
        EMB[w] = rng.uniform(-1, 1, D)
    return EMB[w]


def block(c, x, y, w):
    if w is None:
        c.ax.add_patch(Rectangle((x, y), BW, S, fc="white", ec="#9a9a9a", lw=1.4, hatch="///", zorder=2))
        c.text(x + BW / 2, y + S + 26, r"$\langle\mathrm{pad}\rangle$", fs=17, color=MUTED)
        return
    for j, v in enumerate(emb(w)):
        g = 0.88 - 0.55 * abs(v)
        c.ax.add_patch(Rectangle((x + j * S, y), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.0, zorder=2))
    c.text(x + BW / 2, y + S + 26, rf"$\mathit{{{w}}}$", fs=18, color=INK)


def draw(k):
    W = X0 + T * (BW + GAP) + 420
    c = Canvas(W, Y0 + 3 * RH + 60)
    for t in range(T):
        c.text(X0 + t * (BW + GAP) + BW / 2, Y0 - 50, rf"$t = {t + 1}$", fs=20, color=MUTED)
    for i, sent in enumerate(SENTS):
        y = Y0 + i * RH
        c.text(X0 - 40, y + S / 2, rf"$\mathrm{{sentence}}\ {i + 1}$", fs=20, ha="right", color=INK)
        for t in range(T):
            x = X0 + t * (BW + GAP)
            if t < len(sent):
                block(c, x, y, sent[t])
            elif k >= 2:
                block(c, x, y, None)
        if k >= 2:
            xm = X0 + T * (BW + GAP) + 60
            for t in range(T):
                c.text(xm + t * 52, y + S / 2, rf"${1 if t < len(sent) else 0}$", fs=20,
                       color=INK if t < len(sent) else MUTED)
    if k >= 2:
        xm = X0 + T * (BW + GAP) + 60
        c.text(xm + 2 * 52, Y0 - 50, r"$\mathrm{mask}$", fs=20, color=MUTED)
    if k >= 3:
        t = 1
        x = X0 + t * (BW + GAP) - 14
        c.ax.add_patch(Rectangle((x, Y0 - 16), BW + 28, 2 * RH + S + 70, fc="none", ec=ACT, lw=4.5, zorder=6))
        c.text(x + (BW + 28) / 2, Y0 + 3 * RH + 20, r"$\mathbf{X}_t\ \ (n \times d)$", fs=22, color=ACT)
    return c


if __name__ == "__main__":
    for k in (1, 2, 3):
        draw(k).save(f"{NAME}-{k}", OUT)
