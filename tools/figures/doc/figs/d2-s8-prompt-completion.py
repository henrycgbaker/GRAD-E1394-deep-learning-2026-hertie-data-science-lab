"""S8 A.2 "Read, then write - in one sequence": S5's one chain that reads, then writes, is how a decoder-only LLM does
every task. The prompt is the reading, the completion is the writing.

Same canvas (2700 x 1300) and the same 12 columns as d2-s5-read-then-write, so it can replace frame 4 of that
figure in place: input tokens on the same x positions and row, outputs on the same row, the feed-back arrows of S5.
  1  the RNN chain is replaced by ONE decoder box over the same token row; <sep> is the end of the prompt; brackets
     "prompt = read" (teal) / "completion = write" (plum), the tints of the encoder / decoder in read-then-write-5
  2  the causal-mask triangle over the whole row: row i = the position that reads, column j = what it may see;
     cells tinted by what is seen (prompt teal, completion plum); the future blank
  3  the block "completion rows x prompt columns" outlined: every token written sees the whole prompt, the job
     cross-attention did in the encoder-decoder
No numbers: the triangle shows which cells are allowed, not attention weights.

The -alt figure (2 frames, same canvas) shows the same rule as arcs from one position back to what it may see:
  1  a prompt position ("the", 4th token) sees itself and the three tokens before it
  2  a completion position (the one that writes "hob") sees the whole prompt and what has been written so far
Outputs d2-s8-prompt-completion-1..3.png/.gif/.png/.svg, d2-s8-prompt-completion-alt-1..2.png/.gif/.png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s7_llm_common import (Canvas, INK, MUTED, TEAL, PLUM, OCHRE, txt, token, width, rbox, tokstr, model_box, arr,
                              render, tint)

NAME = "d2-s8-prompt-completion"
SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf", "<eos>"]
INP = SRC + ["<sep>"] + TGT[:-1]                  # 12 input tokens
CW, CH = 2700, 1300
X = [266 + 200 * k + (40 if k >= 5 else 0) for k in range(12)]   # the columns of d2-s5-read-then-write
Y_OUT, Y_IN, Y_CAP = 650, 1070, 1200
MY0, MY1 = 760, 960                               # decoder box (where the RNN states were)
FS = 24
NP = 6                                            # prompt length incl. <sep>
M_Y0, M_RH = 136, 36                              # the mask matrix: top and row height
FEED = "#8a8a8a"


def tok_w(c, s):
    return max(width(c, tokstr(s), FS) + 34, 80)


def row(c, y=Y_IN, cur=None, seen=12):
    """The input tokens as plain text, exactly as in d2-s5-read-then-write (fs 23); cur = the reading position."""
    for k, s in enumerate(INP):
        col = INK if k < seen else "#c4c4c4"
        if k == cur:
            w = width(c, tokstr(s), 23)
            rbox(c, X[k] - w / 2 - 14, y - 32, w + 28, 64, ec=INK, fc="white", lw=3.4, r=12, z=4)
        txt(c, X[k], y, tokstr(s), fs=23, color=col)
    txt(c, X[5], y + 46, "end of prompt", fs=20, color=MUTED if seen > 5 else "#c4c4c4")


def bracket(c, x0, x1, y, col, label):
    c.ax.plot([x0, x0, x1, x1], [y - 22, y, y, y - 22], color=col, lw=3.4, zorder=5, solid_joinstyle="miter")
    txt(c, (x0 + x1) / 2, y + 40, label, fs=25, color=col)


def decoder(c):
    model_box(c, X[0] - 110, MY0, X[11] + 110 - (X[0] - 110), MY1 - MY0, label="decoder",
              sub="one stack of blocks, causal mask", fs=32)
    for k in range(12):
        arr(c, (X[k], Y_IN - 30), (X[k], MY1 + 6), color="#8a8a8a", lw=3.0, head=20)
    for j, w in enumerate(TGT):                   # the writing positions predict the next token
        k = 5 + j
        arr(c, (X[k], MY0 - 6), (X[k], Y_OUT + 30), color=OCHRE, lw=3.4, head=22)
        txt(c, X[k], Y_OUT, tokstr(w), fs=24)
        if j < 6:
            c.ax.add_patch(FancyArrowPatch((X[k] + 20, Y_OUT + 28), (X[k + 1] - 22, MY0 - 8), arrowstyle="-|>",
                                           mutation_scale=18, lw=2.2, color=FEED, zorder=2, shrinkA=0, shrinkB=0))
    bracket(c, X[0] - 95, X[5] + 95, Y_CAP - 50, TEAL, "prompt = read")
    bracket(c, X[6] - 95, X[11] + 95, Y_CAP - 50, PLUM, "completion = write")


def mask(c, hot=False):
    """Row i = the position that reads; column j = the token it may see (columns aligned with the token row)."""
    for i in range(12):
        y = M_Y0 + i * M_RH
        for j in range(12):
            x = X[j] - 100
            if j <= i:
                col = TEAL if j < NP else PLUM
                fc = tint(col, 0.55 if (hot and i >= NP and j < NP) else 0.32)
                c.ax.add_patch(Rectangle((x, y), 200, M_RH, fc=fc, ec="white", lw=2.0, zorder=3))
            else:
                c.ax.add_patch(Rectangle((x, y), 200, M_RH, fc="#f7f7f7", ec="white", lw=2.0, zorder=3))
        txt(c, X[i], y + M_RH / 2 + 1, tokstr(INP[i]), fs=20, color=INK, z=5)
    txt(c, X[9], M_Y0 + 1.6 * M_RH, "masked: the future", fs=25, color="#a8a8a8")
    if hot:
        y0, y1 = M_Y0 + NP * M_RH, M_Y0 + 12 * M_RH
        c.ax.add_patch(Rectangle((X[0] - 100, y0), X[5] + 100 - (X[0] - 100), y1 - y0, fc="none", ec=INK, lw=4.2,
                                 zorder=6))
        txt(c, X[9], M_Y0 + 4.0 * M_RH, "every token written sees the whole prompt:", fs=25, color=INK)
        txt(c, X[9], M_Y0 + 5.1 * M_RH, "the job cross-attention did", fs=25, color=INK)
        c.ax.plot([X[5] + 102, X[7] - 60], [M_Y0 + 6.6 * M_RH, M_Y0 + 5.6 * M_RH], color=INK, lw=2.6, zorder=6)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "one decoder: read the prompt, then write, in one sequence" if f == 1 else
        "the causal mask over the whole sequence", fs=30, ha="left")
    row(c)
    decoder(c)
    if f >= 2:
        mask(c, hot=f >= 3)
    return c


# ---------------------------------------------------------------- alt: arcs from one position
Y_ALT = 640                                       # alt: token row


def arcs(c, q):
    """Attention arcs from position q back to every position it may see (itself included), bowing below the row."""
    yb = Y_ALT - 34
    for j in range(q + 1):
        col = TEAL if j < NP else PLUM
        if j == q:                                # itself: the outlined box
            continue
        c.ax.add_patch(FancyArrowPatch((X[q] - 8, yb), (X[j], yb), connectionstyle="arc3,rad=0.42",
                                       arrowstyle="-|>", mutation_scale=18, lw=3.0, color=col, zorder=3))


def draw_alt(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    q = 3 if f == 1 else 7
    row(c, y=Y_ALT, cur=q, seen=q + 1)
    arcs(c, q)
    bracket(c, X[0] - 95, X[5] + 95, Y_ALT + 330, TEAL, "prompt = read")
    bracket(c, X[6] - 95, X[11] + 95, Y_ALT + 330, PLUM, "completion = write")
    if f == 1:
        txt(c, 60, 70, "a prompt token sees itself and the prompt before it", fs=30, ha="left")
    else:
        txt(c, 60, 70, "a token being written sees the whole prompt and what has been written", fs=30, ha="left")
        txt(c, X[q], Y_ALT + 190, tokstr("hob"), fs=26)
        arr(c, (X[q], Y_ALT + 40), (X[q], Y_ALT + 160), color=OCHRE, lw=3.4, head=22)
        txt(c, X[q] + 60, Y_ALT + 190, "the next token it writes", fs=22, ha="left", color=MUTED)
    txt(c, X[min(q + 2, 11)] + 120, Y_ALT - 70, "not yet there: the future", fs=22, color="#b0b0b0")
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [2800, 3000, 4000])
    render(NAME + "-alt", draw_alt, [1, 2], [3000, 4000])
