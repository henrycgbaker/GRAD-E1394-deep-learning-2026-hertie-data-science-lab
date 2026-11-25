"""S8 A.1 "Every part is one you have met": an LLM = decoder wiring + next-token objective + scale + post-training.

The d2-s6-pipeline figure, drawn by that script's own draw() so every pixel of the pipeline is identical, with
Day 2's earlier pictures landing on it in miniature, one session per frame:
  1  the pipeline, plain (same pixels as d2-s6-pipeline; the canvas only grows downwards)
  2  S5: the read-then-write chain in miniature; it lands on the feed-back loop (next token appended, run again)
  3  S6: the causal attention matrix in miniature (the lower-triangular weights of d2-s6-causal-mask); it lands on
     the attention box
  4  S7: the block stack in miniature; S7 chips land on the tokeniser, the blocks x N and the head
     (decoder-only wiring, next-token objective)
  5  two tags outside the pipeline: "x scale" above the blocks, "+ post-training" above the head
The miniatures are glyphs (no numbers) except the S6 triangle, whose shades are the attention weights printed in
d2-s6-causal-mask (rows 1..5 of A = softmax(S + M)).
Data (X, the attention weights, the next-token probabilities) is greyscale; learned weights keep their colours (C3 style,
c3_style.block; the attention weights A get a plum glow).

Outputs
  d2-s8-llm-assembly-1..5.png, .gif, .png/.svg (= frame 5)   canvas 3060 x 1200: the pipeline at the same pixels as
                                                             d2-s6-pipeline (3060 x 780), the miniature cards below
  d2-s8-llm-assembly-alt-1..5.png, .gif, .png/.svg            canvas 3060 x 780, exactly d2-s6-pipeline's canvas:
                                                             session chips only (no miniatures), for a slide that
                                                             swaps the two images in place."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from d2_s7_llm_common import render, INK, MUTED, TEAL, PLUM, BLUE, TERRA, OCHRE, SAGE, tint, arr
from d2_s6_common import W, C_ATT, C_MLP

_spec = importlib.util.spec_from_file_location("d2_s6_pipeline", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                             "d2-s6-pipeline.py"))
PIPE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PIPE)

# Data passing through the network is greyscale, learned weights keep their colours: d2-s6-pipeline.py now draws X,
# P and the next-token bars in the C3 style itself (c3_style), so this figure no longer re-colours them. The
# miniatures below use c3_style.block too.
from c3_style import block, glow

DATA_BAR = "#c8c8c8"                                 # the pipeline's next-token bar grey (BAR_G)


NAME = "d2-s8-llm-assembly"
CW, CH_FULL, CH_ALT = 3060, 1200, 780
CHIP = "#3a3a3a"
Y_LOOP = 735                                         # the feed-back loop runs along this line
# the causal attention weights of d2-s6-causal-mask (rows sum to 1)
A_CAUSAL = np.array([[1.00, 0, 0, 0, 0],
                     [0.46, 0.54, 0, 0, 0],
                     [0.35, 0.03, 0.62, 0, 0],
                     [0.10, 0.00, 0.66, 0.24, 0],
                     [0.05, 0.08, 0.82, 0.02, 0.03]])
# pipeline anchor points (from d2-s6-pipeline.py)
P_TEXT = (190, 510)                                  # bottom of the text box
P_BARS = (2700, 560)                                 # below the next-token bars
P_ATT = (1620, 305)                                  # top of the attention box
P_TOK = (467, 452)                                   # under the tokenise arrow
P_BLOCKS = (2010, 245)                               # top-right corner of the block stack
P_HEAD = (2340, 322)                                 # top-right corner of the head


def rb(c, x0, y0, w, h, ec, fc="white", lw=3.0, r=16, z=8, ls="-"):
    c.ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                  zorder=z, ls=ls))


def chip(c, x, y, s, fs=24):
    """A session badge: dark rounded tag with white label, centred on (x, y)."""
    w = 96 if len(s) <= 2 else 26 * len(s)
    rb(c, x - w / 2, y - 26, w, 52, ec="white", fc=CHIP, lw=2.5, r=12, z=20)
    c.ax.text(x, y + 1, rf"$\mathbf{{{s}}}$", fontsize=fs, color="white", ha="center", va="center", zorder=21)


def tag(c, x, y, s, col):
    from d2_s7_llm_common import width
    w = width(c, s, 26, fam="cmr10") + 50
    rb(c, x - w / 2, y - 30, w, 60, ec=col, fc=tint(col, 0.18), lw=3.6, r=14, z=20)
    c.ax.text(x, y + 1, s, fontsize=26, color=INK, ha="center", va="center", zorder=21, family="cmr10")


def loop(c):
    """S5: the next token goes back into the text, and the model runs again."""
    c.ax.plot([P_BARS[0], P_BARS[0], P_TEXT[0]], [P_BARS[1], Y_LOOP, Y_LOOP], color=INK, lw=4.2, zorder=6,
              solid_joinstyle="miter", solid_capstyle="butt")
    arr(c, (P_TEXT[0], Y_LOOP + 2), (P_TEXT[0], P_TEXT[1] + 8), color=INK, lw=4.2, head=28, z=6)
    c.ax.text(2560, Y_LOOP - 26, W("append the next token, run again"), fontsize=21, color=INK, ha="right",
              va="center", zorder=7)


# ---------------------------------------------------------------- the miniatures (cards below the pipeline)
CARD_Y0, CARD_H = 830, 330
CARDS = {"S5": (60, 900), "S6": (1080, 1920), "S7": (2100, 3000)}
TITLES = {"S5": "next token, fed back", "S6": "attention with a causal mask",
          "S7": "decoder only, next-token head"}


def card(c, s):
    x0, x1 = CARDS[s]
    rb(c, x0, CARD_Y0, x1 - x0, CARD_H, ec="#8a8a8a", fc="white", lw=3, r=20, z=2)
    chip(c, x0 + 70, CARD_Y0 + 50, s)
    c.ax.text(x0 + 140, CARD_Y0 + 50, W(TITLES[s]), fontsize=23, color=INK,
              ha="left", va="center", zorder=7)
    gx0, gy0 = x0 + 40, CARD_Y0 + 100                 # glyph area
    {"S5": mini_rnn, "S6": mini_causal, "S7": mini_blocks}[s](c, gx0, gy0, x1 - x0 - 80, CARD_H - 120)


def mini_rnn(c, x0, y0, w, h):
    """Read-then-write chain: 6 steps; state strips joined by the recurrence, outputs fed back as inputs."""
    n, S = 6, 18
    xs = x0 + 60 + np.arange(n) * (w - 120) / (n - 1)
    ys, yi, yo = y0 + h / 2 + 10, y0 + h - 12, y0 + 18
    rng = np.random.default_rng(3)
    for k, x in enumerate(xs):
        block(c, x - 2 * S, ys - S / 2, rng.uniform(-1, 1, (1, 4)), S=S, scale=1.0, z=5, grid_lw=1.0,
              frame_lw=1.6)                                    # the state h: data, C3 greyscale
        rb(c, x - 26, yi - 15, 52, 30, ec="#9a9a9a", fc="white", lw=2, r=6, z=5)
        arr(c, (x, yi - 17), (x, ys + S / 2 + 4), color=BLUE, lw=3, head=16, z=4)
        if k:
            arr(c, (xs[k - 1] + 2 * S + 3, ys), (x - 2 * S - 4, ys), color=TERRA, lw=3, head=16, z=4)
        if k >= 2:
            rb(c, x - 26, yo - 15, 52, 30, ec=OCHRE, fc=tint(OCHRE, 0.25), lw=2.2, r=6, z=5)
            arr(c, (x, ys - S / 2 - 4), (x, yo + 17), color=OCHRE, lw=3, head=16, z=4)
            if k < n - 1:
                arr(c, (x + 16, yo + 16), (xs[k + 1] - 16, yi - 16), color="#8a8a8a", lw=2.2, head=14, z=3)


def mini_causal(c, x0, y0, w, h):
    """The 5 x 5 causal attention weights A in the C3 style: data, greyscale (0 light, 1 dark; the masked future
    left blank white), with A's plum glow (decision 1b)."""
    S = 40
    gx = x0 + w / 2 - 2.5 * S
    glow(c, gx, y0, 5 * S, 5 * S, PLUM, z=4)
    block(c, gx, y0, A_CAUSAL, S=S, prob=True, z=5)
    for i in range(5):                                       # the masked future: blank white cells
        for j in range(i + 1, 5):
            c.ax.add_patch(Rectangle((gx + j * S + 1.2, y0 + i * S + 1.2), S - 2.4, S - 2.4, fc="white", ec="none",
                                     zorder=5.5))
    # ("each position sees only itself and the past" is said on the slide, not in the figure)


def mini_blocks(c, x0, y0, w, h):
    """Token ids -> four blocks (attention + MLP) -> head: the decoder-only stack."""
    ym = y0 + h / 2 - 10
    for k in range(4):                                       # token ids
        rb(c, x0 + 10, ym - 62 + 32 * k, 52, 24, ec="#9a9a9a", fc="#ececec", lw=2, r=5, z=5)
    xs = x0 + 165 + np.arange(4) * 135
    arr(c, (x0 + 70, ym), (xs[0] - 58, ym), color="#4a4a4a", lw=3, head=16, z=4)
    for k, x in enumerate(xs):
        rb(c, x - 52, ym - 40, 104, 80, ec="#4a4a4a", fc="white", lw=3, r=10, z=5)
        for dx, col in ((-22, C_ATT), (22, C_MLP)):
            rb(c, x + dx - 17, ym - 22, 34, 44, ec=col, fc=tint(col, 0.3), lw=2.2, r=5, z=6)
        if k < 3:
            arr(c, (x + 54, ym), (xs[k + 1] - 56, ym), color="#4a4a4a", lw=3, head=16, z=4)
    xh = xs[-1] + 120
    arr(c, (xs[-1] + 54, ym), (xh - 30, ym), color="#4a4a4a", lw=3, head=16, z=4)
    rb(c, xh - 26, ym - 40, 52, 80, ec=OCHRE, fc=tint(OCHRE, 0.35), lw=2.6, r=8, z=5)
    for k, p in enumerate((1.0, 0.6, 0.35)):
        c.ax.add_patch(Rectangle((xh + 44, ym - 34 + 24 * k), 70 * p, 16, fc=DATA_BAR, ec="none", zorder=5))
    c.ax.text((xs[0] + xs[-1]) / 2, ym + 78, r"$\times N$", fontsize=24, color=INK, ha="center", va="center")


# ---------------------------------------------------------------- frames
def draw(k, alt=False):
    c = PIPE.draw()
    if not alt:                                              # grow the canvas downwards: the pipeline keeps its pixels
        c.fig.set_size_inches(CW / 150, CH_FULL / 150)
        c.ax.set_ylim(CH_FULL, 0)
        c.H = CH_FULL
    c.fig.canvas.draw()
    if k >= 2:
        loop(c)
        chip(c, 1500, Y_LOOP, "S5")
        if not alt:
            card(c, "S5")
    if k >= 3:
        chip(c, P_ATT[0] - 70, P_ATT[1], "S6")
        if not alt:
            card(c, "S6")
    if k >= 4:
        for p in (P_TOK, P_BLOCKS, P_HEAD):
            chip(c, *p, "S7")
        if not alt:
            card(c, "S7")
    if k >= 5:
        tag(c, 1762, 46, r"$\times$ scale", TEAL)
        tag(c, 2560, 46, "+ post-training", PLUM)
    return c


if __name__ == "__main__":
    render(NAME, lambda k: draw(k), [1, 2, 3, 4, 5], [2000, 2600, 2600, 2600, 4000])
    render(NAME + "-alt", lambda k: draw(k, alt=True), [1, 2, 3, 4, 5], [2000, 2600, 2600, 2600, 4000])
