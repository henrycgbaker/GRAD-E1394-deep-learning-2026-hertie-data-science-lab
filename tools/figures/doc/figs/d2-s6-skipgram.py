"""S6: skip-gram as a two-matrix network, in row form. The centre word is a one-hot row o (1 x V);
v = o W picks one row of the embedding matrix W (V x N, teal: this is what is kept); the scores v W' (W': N x V,
grey, usually discarded) go through a softmax over the vocabulary. Training pushes up the probability of the
context words of "the man loves his son" (dark bars, ink labels). Probabilities are illustrative.
Data (o, v, the probabilities) are greyscale; the learned W keeps its teal (W' stays grey, as before)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_common import Canvas, OUT, BLUE, TEAL, OCHRE, MUTED, EDGE, tint, cell
from c3_style import block, highlight, activation, INK
from c3_2b import SUF, LIFT, pglow, ncol

vocab = ["a", "his", "loves", "man", "river", "son", "the", "tractor"]
ctx = {"his", "man", "son", "the"}
p = [0.03, 0.17, 0.01, 0.19, 0.02, 0.16, 0.22, 0.01]
V, N, s = 8, 4, 62
c = Canvas(2740, 800)
Y = 420                     # centre line
GREYC = "#c8c8c8"
HOT = (0.55, 0.55, 0.55)             # the 1 of the one-hot row (data: greyscale)
VDATA = (0.62, 0.62, 0.62)           # v = oW (data: greyscale; illustrative, no values)
BAR = "#8a8a8a"             # high-probability (context) bars
DARKTXT = "#1a1a1a"


def label_cols(x0, words, y, colours):
    for k, w in enumerate(words):
        c.text(x0 + (k + .5) * s, y, rf"$\mathit{{{w}}}$", fs=22, color=colours[k], ha="center", va="top",
               rotation=90)


def arrow(x0, x1):
    c.arrow((x0, Y), (x1, Y), 0, 0, color=MUTED, lw=4, head=26, gap=0)


# one-hot o (1 x V)
x = 80
o = np.array([[1.0 if w == "loves" else 0.0 for w in vocab]])
block(c, x, Y - s / 2, o, S=s, prob=True)                 # C3: one-hot data, grey
for k in range(V):
    hot = vocab[k] == "loves"
    c.text(x + (k + .5) * s, Y, "$1$" if hot else "$0$", fs=24, color=DARKTXT if hot else MUTED, z=8)
label_cols(x, vocab, Y + s / 2 + 18, [DARKTXT if w == "loves" else MUTED for w in vocab])
c.text(x + V * s / 2, Y - s / 2 - 50, r"$o\ \ (1 \times V)$", fs=28)
xo_end = x + V * s
# W (V x N)
xW = xo_end + 150
arrow(xo_end + 25, xW - 25)
Wv = np.random.default_rng(3).uniform(-1, 1, (V, N))     # illustrative weights (no values shown)
block(c, xW, Y - V * s / 2, Wv, weight=TEAL, S=s, scale=1.0)            # C3: learned weight, teal
highlight(c, xW, Y - V * s / 2 + vocab.index("loves") * s, 1, N, S=s, color=INK)   # the row o picks
c.text(xW + N * s / 2, Y - V * s / 2 - 50, r"$W\ \ (V \times N)$", fs=28, color=TEAL)
# v = o W (1 x N)
xv = xW + N * s + 150
arrow(xW + N * s + 25, xv - 25)
pglow(c, xv, Y - s / 2, N * s, s, TEAL)                  # 2b: v = oW is the product of the table W
block(c, xv, Y - s / 2, Wv[[vocab.index("loves")]], S=s, scale=1.0)    # C3: v = that row, as data (grey)
c.text(xv + N * s / 2, Y - s / 2 - 50 - LIFT, r"$v = oW$", fs=28, color=ncol(TEAL, INK))
c.text(xv + N * s / 2, Y + s / 2 + 45, r"$1 \times N$", fs=24, color=MUTED)
# W' (N x V)
xW2 = xv + N * s + 150
arrow(xv + N * s + 25, xW2 - 25)
W2 = np.random.default_rng(4).uniform(-1, 1, (N, V))
block(c, xW2, Y - N * s / 2, W2, weight="#9a9a9a", S=s, scale=1.0)       # C3: a weight, kept in its grey
c.text(xW2 + V * s / 2, Y - N * s / 2 - 50, r"$W'\ \ (N \times V)$", fs=28, color=MUTED)
# softmax output (1 x V) with probability bars above
xp = xW2 + V * s + 190
activation(c, xW2 + V * s + 20, xp - 20, Y, r"$\mathrm{softmax}$", fs=22)      # C3: the activation in red
cols = [BAR if w in ctx else GREYC for w in vocab]
block(c, xp, Y - s / 2, np.array([p]), S=s, prob=True)                  # C3: probabilities, grey data
for k in range(V):
    h = p[k] * 1150
    cell(c, xp + k * s + 8, Y - s / 2 - 12 - h, s - 16, h, cols[k], ec="none", lw=0)
label_cols(xp, vocab, Y + s / 2 + 18, [DARKTXT if w in ctx else MUTED for w in vocab])
c.text(xp + V * s / 2, Y - s / 2 - 330, r"$\mathrm{softmax}(vW')$", fs=28)
c.save("d2-s6-skipgram" + SUF, OUT)
