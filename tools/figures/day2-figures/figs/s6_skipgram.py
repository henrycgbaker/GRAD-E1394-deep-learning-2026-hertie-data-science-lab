"""S6 · Skip-gram as a two-matrix network, in row form: the one-hot centre word o (1 x V)
picks one row of W (V x N), its embedding v = oW (teal); vW' (W' is N x V) scores every
vocabulary word and the softmax is trained to put probability on the observed context
words (gold) of 'loves' in 'the man loves his son' (window m = 2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

words = ["a", "his", "loves", "man", "river", "son", "the", "tractor"]
centre, ctx = "loves", {"his", "man", "son", "the"}
probs = [0.06, 0.37, 0.02, 0.41, 0.04, 0.35, 0.47, 0.02]
c = 0.36
fig, ax = canvas(16.3, 4.6)
yb = 2.0                           # baseline of the one-row vectors

# o (1 x V)
ox = 0.3
for k, w in enumerate(words):
    on = w == centre
    ax.add_patch(Rectangle((ox + k * c, yb), c, c, fc=tint(BLUE, 0.9) if on else WHITE,
                           ec=INK, lw=1.4, zorder=2))
    label(ax, ox + (k + 0.5) * c, yb + c / 2, "1" if on else "0", size=SMALL + 1,
          color=WHITE if on else GREY, zorder=3)
    ax.text(ox + (k + 0.5) * c, yb - 0.12, w, rotation=90, ha="center", va="top",
            fontsize=SMALL, color=BLUE if on else GREY, style="italic")
label(ax, ox + 4 * c, yb + c + 0.6, r"$o$", size=BASE + 3)
label(ax, ox + 4 * c, yb + c + 0.25, r"$o_{\mathrm{loves}} = 1$", color=BLUE, size=SMALL + 1)
label(ax, ox + 4 * c, yb - 1.15, r"$1 \times V$", color=GREY, size=SMALL + 1)
arrow(ax, (ox + 8 * c + 0.15, yb + c / 2), (ox + 8 * c + 0.85, yb + c / 2), color=GREY)

# W (V x N)
wx, N = 4.25, 4
wtop = yb + c / 2 + 4 * c          # centre the 8 rows on the arrow line
for i, w in enumerate(words):
    on = w == centre
    for j in range(N):
        ax.add_patch(Rectangle((wx + j * c, wtop - (i + 1) * c), c, c,
                               fc=TEAL if on else tint(TEAL, 0.12), ec=WHITE, lw=1.2, zorder=2))
ax.add_patch(Rectangle((wx, wtop - 8 * c), N * c, 8 * c, fc="none", ec=TEAL, lw=2.2, zorder=3))
label(ax, wx + N * c / 2, wtop + 0.62, r"$W$", size=BASE + 3)
label(ax, wx + N * c / 2, wtop + 0.25, "row loves", color=TEAL, size=SMALL + 1)
label(ax, wx + N * c / 2, wtop - 8 * c - 0.28, r"$V \times N$", color=GREY, size=SMALL + 1)
arrow(ax, (wx + N * c + 0.15, yb + c / 2), (wx + N * c + 0.85, yb + c / 2), color=GREY)

# v = oW (1 x N)
vx = wx + N * c + 1.0
for j in range(N):
    ax.add_patch(Rectangle((vx + j * c, yb), c, c, fc=TEAL, ec=WHITE, lw=1.2, zorder=2))
label(ax, vx + N * c / 2, yb + c + 0.6, r"$v = oW$", size=BASE + 3)
label(ax, vx + N * c / 2, yb + c + 0.25, "embedding", color=TEAL, size=SMALL + 1)
label(ax, vx + N * c / 2, yb - 0.28, r"$1 \times N$", color=GREY, size=SMALL + 1)
arrow(ax, (vx + N * c + 0.15, yb + c / 2), (vx + N * c + 0.85, yb + c / 2), color=GREY)

# W' (N x V)
px = vx + N * c + 1.0
ptop = yb + c / 2 + 2 * c
for i in range(N):
    for j in range(8):
        ax.add_patch(Rectangle((px + j * c, ptop - (i + 1) * c), c, c, fc=CELL, ec=WHITE, lw=1.2,
                               zorder=2))
ax.add_patch(Rectangle((px, ptop - N * c), 8 * c, N * c, fc="none", ec=GREY, lw=2.0, zorder=3))
label(ax, px + 4 * c, ptop + 0.62, r"$W'$", size=BASE + 3)
label(ax, px + 4 * c, ptop + 0.25, "context side", color=GREY, size=SMALL + 1)
label(ax, px + 4 * c, ptop - N * c - 0.28, r"$N \times V$", color=GREY, size=SMALL + 1)
arrow(ax, (px + 8 * c + 0.15, yb + c / 2), (px + 8 * c + 0.85, yb + c / 2), color=GREY)

# softmax(vW') over the vocabulary
sx = px + 8 * c + 1.0
for k, (w, p) in enumerate(zip(words, probs)):
    hit = w in ctx
    ax.add_patch(Rectangle((sx + k * c, yb), c, c, fc=WHITE, ec=INK, lw=1.4, zorder=2))
    ax.add_patch(Rectangle((sx + k * c + 0.05, yb + c + 0.04), c - 0.1, p * 3.2,
                           fc=GOLD if hit else RULE, ec="none", zorder=2))
    ax.text(sx + (k + 0.5) * c, yb - 0.12, w, rotation=90, ha="center", va="top",
            fontsize=SMALL, color=GOLD if hit else GREY, style="italic")
label(ax, sx + 4 * c, yb + c + 1.95, r"$\mathrm{softmax}(vW')$", size=BASE + 3)
label(ax, sx + 4 * c, yb + c + 1.62, "context words", color=GOLD, size=SMALL + 1)
label(ax, sx + 4 * c, yb - 1.15, r"$1 \times V$", color=GREY, size=SMALL + 1)

save(fig, "s6_skipgram")
