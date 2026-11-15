"""S6: skip-gram as a two-matrix network, in row form. The centre word is a one-hot row o (1 x V);
v = o W picks one row of the embedding matrix W (V x N, teal: this is what is kept); the scores v W' (W': N x V,
grey, usually discarded) go through a softmax over the vocabulary. Training pushes up the probability of the
context words of "the man loves his son" (ochre). Probabilities are illustrative."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_common import Canvas, OUT, BLUE, TEAL, OCHRE, MUTED, EDGE, tint, cell

vocab = ["a", "his", "loves", "man", "river", "son", "the", "tractor"]
ctx = {"his", "man", "son", "the"}
p = [0.03, 0.17, 0.01, 0.19, 0.02, 0.16, 0.22, 0.01]
V, N, s = 8, 4, 62
c = Canvas(2700, 800)
Y = 420                     # centre line
GREYC = "#c4c4c4"


def label_cols(x0, words, y, colours):
    for k, w in enumerate(words):
        c.text(x0 + (k + .5) * s, y, rf"$\mathit{{{w}}}$", fs=22, color=colours[k], ha="center", va="top",
               rotation=90)


def arrow(x0, x1):
    c.arrow((x0, Y), (x1, Y), 0, 0, color=MUTED, lw=4, head=26, gap=0)


# one-hot o (1 x V)
x = 80
for k in range(V):
    hot = vocab[k] == "loves"
    cell(c, x + k * s, Y - s / 2, s, s, BLUE if hot else "white", ec=EDGE, lw=2.5)
    c.text(x + (k + .5) * s, Y, "$1$" if hot else "$0$", fs=24, color="white" if hot else MUTED, z=8)
label_cols(x, vocab, Y + s / 2 + 18, [BLUE if w == "loves" else MUTED for w in vocab])
c.text(x + V * s / 2, Y - s / 2 - 50, r"$o\ \ (1 \times V)$", fs=28)
xo_end = x + V * s
# W (V x N)
xW = xo_end + 150
arrow(xo_end + 25, xW - 25)
for r in range(V):
    for k in range(N):
        cell(c, xW + k * s, Y - V * s / 2 + r * s, s, s, TEAL if vocab[r] == "loves" else tint(TEAL, 0.15),
             ec="white", lw=2)
c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
    (xW, Y - V * s / 2), N * s, V * s, fill=False, ec=TEAL, lw=4, zorder=4))
c.text(xW + N * s / 2, Y - V * s / 2 - 50, r"$W\ \ (V \times N)$", fs=28, color=TEAL)
# v = o W (1 x N)
xv = xW + N * s + 150
arrow(xW + N * s + 25, xv - 25)
for k in range(N):
    cell(c, xv + k * s, Y - s / 2, s, s, TEAL, ec="white", lw=2.5)
c.text(xv + N * s / 2, Y - s / 2 - 50, r"$v = oW$", fs=28, color=TEAL)
c.text(xv + N * s / 2, Y + s / 2 + 45, r"$1 \times N$", fs=24, color=MUTED)
# W' (N x V)
xW2 = xv + N * s + 150
arrow(xv + N * s + 25, xW2 - 25)
for r in range(N):
    for k in range(V):
        cell(c, xW2 + k * s, Y - N * s / 2 + r * s, s, s, "#ececec", ec="white", lw=2)
c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
    (xW2, Y - N * s / 2), V * s, N * s, fill=False, ec="#9a9a9a", lw=4, zorder=4))
c.text(xW2 + V * s / 2, Y - N * s / 2 - 50, r"$W'\ \ (N \times V)$", fs=28, color=MUTED)
# softmax output (1 x V) with probability bars above
xp = xW2 + V * s + 150
arrow(xW2 + V * s + 25, xp - 25)
cols = [OCHRE if w in ctx else GREYC for w in vocab]
for k in range(V):
    cell(c, xp + k * s, Y - s / 2, s, s, "white", ec=EDGE, lw=2.5)
    h = p[k] * 1150
    cell(c, xp + k * s + 8, Y - s / 2 - 12 - h, s - 16, h, cols[k], ec="none", lw=0)
label_cols(xp, vocab, Y + s / 2 + 18, [OCHRE if w in ctx else MUTED for w in vocab])
c.text(xp + V * s / 2, Y - s / 2 - 330, r"$\mathrm{softmax}(vW')$", fs=28)
c.save("d2-s6-skipgram", OUT)
