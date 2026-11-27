"""S7 LLMs: the context window, then in-context learning.

Top: everything the model knows about your task is in one token budget. A 4,096-token window is filled, one
segment per frame, with a system prompt, few-shot examples, retrieved documents (codebook passages), the
conversation, and the answer being written; what is left is free. Segment widths are proportional to the
token counts in SEG (illustrative, they sum to 4,096).

Bottom: in-context learning on one manifesto sentence. The same model, with the same weights, gets a zero-shot
prompt and then a few-shot prompt; its distribution over the policy-domain labels moves although no weight
changes. The label probabilities are hand-specified, illustrative (each row sums to 1), as in the other
toy-model figures of this session.

Frames: 1-5 the segments; 6 the free space and the budget; 7 zero-shot; 8 few-shot, no weights changed.
Outputs: d2-s7-llm-context-window-1.png ... -8.png, .gif, static .png/.svg (= last frame); and
d2-s7-llm-context-window-budget.png, frame 6 cropped to the budget strip (title, bar and segment boxes) for
the retrieval slide (replaces a CSS crop)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (OUT, Canvas, INK, MUTED, OCHRE, TEAL, SAGE, TERRA, BLUE, GHOST, TT, txt, rbox, model_box,
                              arr, hbars, progress, render, tint, width)

NAME = "d2-s7-llm-context-window"
N_CTX = 4096
SEG = [  # name, tokens, colour, snippet lines (what the segment holds)
    ("system prompt", 150, "#7a7a7a", ["Code each sentence", "into 7 domains."]),
    ("few-shot examples", 450, SAGE, ["Cut corporation tax", "-> economy  (x 3)"]),
    ("retrieved documents", 1800, TERRA, ["codebook 504: welfare", "expansion ...  (x 3)"]),
    ("conversation", 900, "#b5b5b5", ["user: Code this:", "Every pensioner ..."]),
    ("answer being written", 250, OCHRE, ["welfare and", "quality of life_"]),
]
FREE = N_CTX - sum(s[1] for s in SEG)
assert FREE > 0

LABELS = ["welfare", "economy", "social groups", "other domains"]
P_ZERO = [0.33, 0.41, 0.14, 0.12]
P_FEW = [0.71, 0.12, 0.11, 0.06]
assert abs(sum(P_ZERO) - 1) < 1e-9 and abs(sum(P_FEW) - 1) < 1e-9
ITEM = "Every pensioner will get free bus travel."
ZERO = ["system: Classify the policy domain.",
        "        Answer with one of 7 labels.",
        "user:   " + ITEM]
FEW = ["system: Classify the policy domain.",
       "        Answer with one of 7 labels.",
       "user:   We will cut corporation tax.",
       "model:  economy",
       "user:   Every child deserves a free nursery place.",
       "model:  welfare and quality of life",
       "user:   We will strengthen NATO's eastern flank.",
       "model:  external relations",
       "user:   " + ITEM]

CW, CH = 2900, 1800
BX0, BX1, BY, BH = 90, 2810, 210, 100           # the budget bar
CARD_Y, CARD_H = 400, 150
YB = 680                                          # part B starts
COLS = [(60, 1390), (1500, 2840)]
STEPS = ["system", "examples", "documents", "conversation", "answer", "budget", "zero-shot", "few-shot"]


def seg_x():
    xs, x = [], BX0
    for _, n, _, _ in SEG:
        w = (BX1 - BX0) * n / N_CTX
        xs.append((x, w))
        x += w
    return xs, x


def part_a(c, f):
    txt(c, 40, 70, "everything the model knows about your task is in the window", fs=32, ha="left")
    xs, xend = seg_x()
    c.ax.add_patch(Rectangle((BX0, BY), BX1 - BX0, BH, fc="white", ec="#9a9a9a", lw=2.5, ls=(0, (5, 4)), zorder=2))
    cw = (BX1 - BX0 - 4 * 30) / 5
    for i, ((name, n, col, lines), (x, w)) in enumerate(zip(SEG, xs)):
        if f < i + 1:
            continue
        on = f == i + 1
        c.ax.add_patch(Rectangle((x, BY), w, BH, fc=tint(col, 0.85) if on else tint(col, 0.55), ec="white",
                                 lw=2.5, zorder=3))
        txt(c, x + w / 2, BY + BH / 2, f"{n:,}", fs=22 if w > 120 else 18, color="white" if on else INK, z=6)
        # the card below, linked to its segment
        cx = BX0 + i * (cw + 30)
        rbox(c, cx, CARD_Y, cw, CARD_H, ec=col if on else tint(col, 0.6), fc="white", lw=3.2 if on else 2.2, r=14)
        c.ax.plot([x + w / 2, x + w / 2, cx + cw / 2, cx + cw / 2],
                  [BY + BH + 4, BY + BH + 28, CARD_Y - 28, CARD_Y - 2], color=tint(col, 0.8), lw=2.2, zorder=1)
        txt(c, cx + 20, CARD_Y + 34, name, fs=23, ha="left", color=INK if on else MUTED)
        for k, ln in enumerate(lines):
            txt(c, cx + 20, CARD_Y + 80 + k * 36, ln, fs=18, ha="left", fam=TT, color=INK if on else MUTED)
    if f >= 6:
        txt(c, (xend + BX1) / 2, BY + BH / 2, f"free\n{FREE:,}", fs=19, color=MUTED, linespacing=1.3)
    txt(c, BX0, BY - 34, f"context window: {N_CTX:,} tokens" if f >= 6 else "context window", fs=24, ha="left",
        color=INK if f >= 6 else MUTED)
    if f >= 6:
        txt(c, BX1, BY - 34, "the weights are fixed; this window is the only place your task can go", fs=22,
            ha="right", color=MUTED)


def part_b(c, f):
    if f < 7:
        return
    txt(c, 40, YB - 10, "in-context learning: change the window, not the weights", fs=30, ha="left")
    for k, (x0, x1) in enumerate(COLS):
        if f < 7 + k:
            continue
        lines, probs = (ZERO, P_ZERO) if k == 0 else (FEW, P_FEW)
        title = "zero-shot prompt" if k == 0 else "few-shot prompt: 3 worked examples"
        txt(c, x0, YB + 70, title, fs=25, ha="left")
        py = YB + 105
        ph = 46 + 40 * len(lines)
        rbox(c, x0, py, x1 - x0, ph, ec="#9a9a9a", fc="white", lw=2.5, r=14)
        for j, ln in enumerate(lines):
            col = INK
            if k == 1 and 2 <= j <= 7:
                col = tint(SAGE, 1.0) if ln.startswith("model") else "#555555"
            txt(c, x0 + 24, py + 42 + j * 40, ln, fs=21, ha="left", fam=TT, color=col)
        my = YB + 105 + 46 + 40 * len(FEW) + 50                     # same height in both columns
        arr(c, (x0 + 310, py + ph + 4), (x0 + 310, my - 6), color="#8a8a8a", lw=3, head=22)
        model_box(c, x0 + 60, my, 500, 170, label="model", sub="same weights", fs=30)
        arr(c, (x0 + 575, my + 85), (x0 + 680, my + 85), color=TEAL, lw=3.6, head=24)
        hbars(c, x0 + 640, my + 85 - 1.5 * 56, LABELS, probs, L=360, rh=56, bh=36, fs=23, vfs=21, label_w=300,
              hot=int(np.argmax(probs)))
    if f >= 8:
        txt(c, CW / 2, CH - 190, "the answer moved from economy to welfare; no weight changed", fs=26, color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    part_a(c, f)
    part_b(c, f)
    progress(c, f - 1, STEPS, CW, CH, w=330)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(1, 9)), 2200, hold=5000)
    c = draw(6)                                         # the budget strip alone: frame 6, cropped
    c.ax.set_ylim(585, 0)
    c.fig.set_size_inches(CW / 150, 585 / 150)
    c.fig.savefig(f"{OUT}/{NAME}-budget.png", dpi=250, facecolor="white")
    print("free", FREE)
