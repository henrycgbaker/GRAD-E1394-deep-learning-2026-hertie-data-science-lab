"""S7 LLMs: a reasoning model writes working tokens before the answer: the same generation loop, longer.

Each cell is one token. Both models get the same question (29 tokens). The chat model writes its answer at
once (8 tokens + <eos> = 9). The reasoning model first writes a thinking segment, <think> ... </think>
(59 tokens of working + the two markers = 61), then the same 9-token answer: 70 written tokens, about 8 times
the forward passes. Token counts were taken once with the GPT-2 tokenizer (exact for that tokenizer, close for
others; the working counted with its line breaks); <think> and </think> are one special token each, as in
Qwen3 / DeepSeek-R1. The working is a short, hand-written trace; real reasoning traces often run to thousands
of tokens.

Outputs: d2-s7-llm-reasoning-tokens-1.png ... -4.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, SAGE, TT, EDGE_G, txt, rbox, model_box, progress,
                              render, tint)

NAME = "d2-s7-llm-reasoning-tokens"
CW, CH = 2900, 1640
Q = ["A majority needs 316 of 630 seats. Party A has 206, B 118 and C 92.",
     "Which two-party coalitions have a majority?"]
THINK = ["A majority needs 316 seats.",
         "A + B = 206 + 118 = 324 >= 316: yes.",
         "A + C = 206 + 92 = 298 < 316: no.",
         "B + C = 118 + 92 = 210: no.",
         "So only A + B has a majority."]
ANSWER = "Only A + B (324 seats)."
N_PROMPT, N_THINK, N_ANS = 29, 59 + 2, 8 + 1        # GPT-2 tokenizer counts; +2 think markers, +1 <eos>

X_CELLS, STEP, CW_ = 560, 22, 18                    # first cell x, cell pitch, cell width
Y_A, Y_B = 390, 735                                 # centre of the cell rows
CELL_H = 92
MODEL_W, MODEL_H = 495, 200
FS_LAB = 25


def cells(c, i0, n, kind, y):
    for i in range(i0, i0 + n):
        x = X_CELLS + i * STEP
        fc, ec = {"prompt": ("white", EDGE_G), "think": (tint(SAGE, 0.35), SAGE), "mark": (SAGE, SAGE),
                  "ans": (tint(OCHRE, 0.45), OCHRE)}[kind]
        c.ax.add_patch(Rectangle((x, y - CELL_H / 2), CW_, CELL_H, fc=fc, ec=ec, lw=1.8, zorder=4))


def seg_label(c, i0, n, y, s, color=MUTED):
    x0, x1 = X_CELLS + i0 * STEP, X_CELLS + (i0 + n) * STEP - (STEP - CW_)
    c.ax.plot([x0, x0, x1, x1], [y + 16, y, y, y + 16], color="#b0b0b0", lw=2.2, zorder=3)
    txt(c, (x0 + x1) / 2, y - 30, s, fs=FS_LAB, color=color)


def row_model(c, y, label, sub, on):
    y0 = y - MODEL_H / 2
    if on:
        model_box(c, 40, y0, MODEL_W, MODEL_H, label=label, sub=sub, fs=25)
    else:
        rbox(c, 40, y0, MODEL_W, MODEL_H, ec="#e3e3e3", fc="white", lw=2.2, r=22, ls=(0, (5, 4)))


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 58, "the same question to both models (one cell = one token):", fs=25, ha="left", color=MUTED)
    for i, s in enumerate(Q):
        txt(c, 40, 120 + 52 * i, s, fs=23, ha="left", fam=TT)

    # row A: chat model
    yl = Y_A - CELL_H / 2 - 24
    row_model(c, Y_A, "chat model", "answers at once", True)
    cells(c, 0, N_PROMPT, "prompt", Y_A)
    seg_label(c, 0, N_PROMPT, yl, f"prompt: {N_PROMPT}")
    cells(c, N_PROMPT, N_ANS, "ans", Y_A)
    seg_label(c, N_PROMPT, N_ANS, yl, f"answer: {N_ANS}", color=INK)
    txt(c, X_CELLS + (N_PROMPT + N_ANS) * STEP + 30, Y_A, ANSWER, fs=24, ha="left", fam=TT)

    # row B: reasoning model
    yl = Y_B - CELL_H / 2 - 24
    row_model(c, Y_B, "reasoning model", "thinks, then answers", k >= 1)
    x0 = X_CELLS + N_PROMPT * STEP
    if k >= 1:
        cells(c, 0, N_PROMPT, "prompt", Y_B)
        seg_label(c, 0, N_PROMPT, yl, f"prompt: {N_PROMPT}")
        cells(c, N_PROMPT, 1, "mark", Y_B)
        cells(c, N_PROMPT + 1, N_THINK - 2, "think", Y_B)
        seg_label(c, N_PROMPT, N_THINK, yl, f"thinking: {N_THINK} tokens, often hidden by the app", color=INK)
        py0 = Y_B + CELL_H / 2 + 22
        rbox(c, x0, py0, 1000, 352, ec=SAGE, fc=tint(SAGE, 0.12), lw=2.6, r=14)
        txt(c, x0 + 24, py0 + 38, "<think>", fs=21, ha="left", fam=TT, color=MUTED)
        for i, s in enumerate(THINK):
            txt(c, x0 + 24, py0 + 85 + 45 * i, s, fs=21, ha="left", fam=TT)
        if k >= 2:
            txt(c, x0 + 24, py0 + 85 + 45 * 5, "</think>", fs=21, ha="left", fam=TT, color=MUTED)
        txt(c, x0 + 1040, py0 + 40, "the same loop as before:", fs=24, ha="left", color=MUTED)
        txt(c, x0 + 1040, py0 + 85, "one forward pass per token", fs=24, ha="left", color=MUTED)
    if k >= 2:
        cells(c, N_PROMPT + N_THINK - 1, 1, "mark", Y_B)
        ia = N_PROMPT + N_THINK
        cells(c, ia, N_ANS, "ans", Y_B)
        seg_label(c, ia, N_ANS, yl, f"{N_ANS}", color=INK)
        py0 = Y_B + CELL_H / 2 + 22
        txt(c, CW - 40, py0 + 175, ANSWER, fs=24, ha="right", fam=TT)
        txt(c, CW - 40, py0 + 228, "the same answer,", fs=24, ha="right", color=MUTED)
        txt(c, CW - 40, py0 + 272, "written after the working", fs=24, ha="right", color=MUTED)

    # cost: tokens the model writes, one forward pass each, on the cell scale above
    yb = 1290
    if k >= 3:
        txt(c, 40, yb - 70, "tokens each model writes:", fs=26, ha="left")
        for j, (lab, segs) in enumerate([("chat", [(N_ANS, "ans")]), ("reasoning", [(N_THINK, "think"), (N_ANS, "ans")])]):
            y = yb + j * 82
            txt(c, X_CELLS - 30, y, lab, fs=25, ha="right")
            x = X_CELLS
            for n, kind in segs:
                fc, ec = (tint(SAGE, 0.35), SAGE) if kind == "think" else (tint(OCHRE, 0.45), OCHRE)
                c.ax.add_patch(Rectangle((x, y - 26), n * STEP - (STEP - CW_), 52, fc=fc, ec=ec, lw=2, zorder=4))
                x += n * STEP
            txt(c, x + 10, y, f"{sum(n for n, _ in segs)}", fs=25, ha="left")
        ratio = (N_THINK + N_ANS) / N_ANS
        txt(c, 1000, yb, f"about {ratio:.0f} times the forward passes: the compute and the wait", fs=25, ha="left")
        txt(c, 2200, yb + 82, "real traces: often thousands", fs=22, ha="left", color=MUTED)
        txt(c, X_CELLS, yb + 160, "worth it on maths, code and planning; little use for a one-word label",
            fs=23, ha="left", color=MUTED)
    progress(c, k, ["chat model", "reasoning: thinking", "reasoning: answer", "cost"], CW, CH, w=480)
    return c


if __name__ == "__main__":
    render(NAME, draw, [0, 1, 2, 3], [2600, 3200, 2800, 3000])
