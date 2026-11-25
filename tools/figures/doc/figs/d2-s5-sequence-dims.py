"""d2-s5-sequence-dims: an observation is an ordered list of tokens, each a 1 x d row; stacked in order they are
X (T x d). Same sentence and grey rows as d2-s5-lm-token-observation (d = 10). Click-through frames, one canvas:
  -1  the words as a sentence, left to right, ending ... <eos>
  -2  + the index under each word: x_1 ... x_5, ..., x_T (the last token is the end-of-sequence token), and under
      them an underbrace: 'an observation'
  -3  the same tokens stacked vertically: five rows, a vertical ellipsis, then <eos> as x_T
  -4  + each token's embedding row, labelled 1 x d
  -5  + the arrow and the stacked matrix X, T x d
The finished frame is also written as d2-s5-sequence-dims.png, and all frames as d2-s5-sequence-dims.gif."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, BLUE, W, SENT
from c3_style import block, FRAME

NAME = "d2-s5-sequence-dims"
D, S = 10, 40
CW, CH = 1720, 640
WORDS = list(SENT) + [r"\langle\mathrm{eos}\rangle"]
ROWY = [110, 165, 220, 275, 330, None, 440]          # row centres; None = the vertical ellipsis slot (y 385)
LX, RX = 330, 1170                                  # left of the token rows, left of X


def greys():
    """token rows as values in [-1, 1] (same draw as d2-s5-lm-token-observation); C3 shades them lightly"""
    rng = np.random.default_rng(11)
    g = [[rng.uniform(-1, 1) for _ in range(D)] for _ in SENT]
    g.append([rng.uniform(-1, 1) for _ in range(D)])
    return g


def row(c, x, y, vals, frame_lw=1.9):
    block(c, x, y, [vals], S=S, scale=1.0, frame_lw=frame_lw)      # C3: grey data row (c3_style)


def underbrace(c, x0, x1, y, h=26, col=INK, lw=2.4):
    """a curly brace under [x0, x1] at height y (y grows downwards), tip pointing down"""
    t = np.linspace(0, 1, 60)
    q = h / 2
    xm = (x0 + x1) / 2
    for a, b, sgn in ((x0, xm, 1), (x1, xm, -1)):
        # each half: a quarter turn down from the end, a straight run, a quarter turn into the tip
        xs = np.concatenate([a + sgn * q * np.sin(t * np.pi / 2), np.linspace(a + sgn * q, b - sgn * q, 2),
                             b - sgn * q + sgn * q * np.sin(t * np.pi / 2)])
        ys = np.concatenate([y + q * (1 - np.cos(t * np.pi / 2)), [y + q, y + q],
                             y + q + q * (1 - np.cos(t * np.pi / 2))])
        c.ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round", zorder=3)


def word(w):
    return rf"${w}$" if w.startswith("\\") else W(w)


def draw(k):
    c = Canvas(CW, CH)
    G = greys()
    if k <= 2:                                       # the sentence, left to right
        xs = [270, 445, 735, 1000, 1150, 1285, 1440]
        for i, w in enumerate(WORDS):
            c.text(xs[i] if i < 5 else xs[i + 1], 270, word(w), fs=34, color=INK)
        c.text(xs[5], 270, r"$\ldots$", fs=34, color=INK)
        if k == 2:
            for i in range(5):
                c.text(xs[i], 335, rf"$\mathbf{{x}}_{{{i + 1}}}$", fs=30, color=BLUE)
            c.text(xs[5], 335, r"$\ldots$", fs=30, color=BLUE)
            c.text(xs[6], 335, r"$\mathbf{x}_T$", fs=30, color=BLUE)
            underbrace(c, xs[0] - 50, xs[6] + 70, 372)      # the whole list x_1 ... x_T is one observation
            c.text((xs[0] - 50 + xs[6] + 70) / 2, 452, W("an observation"), fs=30, color=INK)
        return c
    # k >= 3: the tokens stacked vertically
    idx = [r"\mathbf{x}_1", r"\mathbf{x}_2", r"\mathbf{x}_3", r"\mathbf{x}_4", r"\mathbf{x}_5", None, r"\mathbf{x}_T"]
    for i, y in enumerate(ROWY):
        if y is None:
            c.text(LX - 70, 385, r"$\vdots$", fs=30, color=INK)
            c.text(LX + D * S / 2 if k >= 4 else LX + 22, 385, r"$\vdots$", fs=30, color=BLUE)
            continue
        w = WORDS[i if i < 5 else 5]
        c.text(LX - 30, y, word(w), fs=28, ha="right", color=INK)
        if k >= 4:
            row(c, LX, y - S / 2, G[i if i < 5 else 5])
            c.text(LX + D * S + 18, y, rf"${idx[i]}$", fs=26, ha="left", color=BLUE)
            c.text(LX + D * S + 92, y, r"$1 \times d$", fs=22, ha="left", color=MUTED)
        else:
            c.text(LX + 10, y, rf"${idx[i]}$", fs=28, ha="left", color=BLUE)
    if k >= 5:
        ymid = 275
        c.ax.add_patch(FancyArrowPatch((LX + D * S + 200, ymid), (RX - 40, ymid), arrowstyle="-|>",
                                       mutation_scale=26, lw=2.5, color="#808080", zorder=3))
        rows = [G[i] for i in range(5)] + [None, G[5]]
        y0 = ymid - 3.5 * S
        for t, vals in enumerate(rows):
            if vals is None:
                c.text(RX + D * S / 2, y0 + t * S + S / 2, r"$\vdots$", fs=26, color=INK)
            else:
                row(c, RX, y0 + t * S, vals, frame_lw=1.6)
        c.ax.add_patch(Rectangle((RX, y0), D * S, 7 * S, fc="none", ec=FRAME, lw=1.9, zorder=4, joinstyle="miter"))
        c.text(RX + D * S / 2, y0 - 42, r"$\mathbf{X}$", fs=34, color=INK)
        c.text(RX + D * S / 2, y0 + 7 * S + 38, r"$T \times d$", fs=26, color=MUTED)
    return c


if __name__ == "__main__":
    for k in range(1, 6):
        draw(k).save(f"{NAME}-{k}", OUT)
    draw(5).save(NAME, OUT)
    fr = [Image.open(os.path.join(OUT, f"{NAME}-{k}.png")).convert("RGB") for k in range(1, 6)]
    fr = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in fr]
    fr[0].save(os.path.join(OUT, f"{NAME}.gif"), save_all=True, append_images=fr[1:], duration=1600, loop=0)
