"""S7 LLMs: a reasoning model writes working tokens before the answer: the same generation loop, longer,
and on a multi-step question with a trap it can be the difference between a wrong and a right answer.

The question: a 630-seat parliament, party A 221 seats, party B 94; does A + B have a majority? The trap: A + B
= 315 is exactly half, and a majority needs MORE than half (316). The chat model answers at once and falls into it
("Yes"); the reasoning model works out the threshold first and gets "No: one seat short". All arithmetic is
computed below. The chat answer is illustrative (a typical immediate mistake), not a logged model output.

Each cell is one token. Token counts were taken once with the GPT-2 tokenizer (exact for that tokenizer, close
for others): question 26 (lines joined by a space); chat answer 11 + <eos>; working 41 (lines joined by line
breaks) + <think> and </think>, one special token each as in Qwen3 / DeepSeek-R1; reasoning answer 9 + <eos>.
Real reasoning traces often run to thousands of tokens.

Outputs: d2-s7-llm-reasoning-tokens-1.png ... -4.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, SAGE, TERRA, TT, BF, EDGE_G, txt, rbox, model_box, progress,
                              render, tint)

NAME = "d2-s7-llm-reasoning-tokens"
CW, CH = 2900, 1640
SEATS, A_, B_ = 630, 221, 94
NEED = SEATS // 2 + 1                                   # a majority is MORE than half
AB = A_ + B_
assert AB == SEATS // 2 and AB < NEED                   # the trap: exactly half
Q = [f"Parliament has {SEATS} seats. Party A has {A_} and party B {B_}.",
     "Does a coalition of A and B have a majority?"]
THINK = [f"A majority is more than half of {SEATS}.",
         f"{SEATS} / 2 = {SEATS // 2}, so it needs {NEED}.",
         f"A + B = {A_} + {B_} = {AB}.",
         f"{AB} < {NEED}: one seat short."]
ANSWER_CHAT = f"Yes: A + B have {AB} of {SEATS} seats."
ANSWER = f"No: {AB}, one short of {NEED}."
N_PROMPT, N_THINK, N_ANS_CHAT, N_ANS = 26, 41 + 2, 11 + 1, 9 + 1   # GPT-2 counts; +2 think markers, +1 <eos>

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
    cells(c, N_PROMPT, N_ANS_CHAT, "ans", Y_A)
    seg_label(c, N_PROMPT, N_ANS_CHAT, yl, f"answer: {N_ANS_CHAT}", color=INK)
    xa = X_CELLS + (N_PROMPT + N_ANS_CHAT) * STEP + 30
    txt(c, xa, Y_A, ANSWER_CHAT, fs=24, ha="left", fam=TT)
    if k >= 2:                                          # once the worked answer is in: the immediate one was wrong
        txt(c, xa, Y_A + 58, f"wrong: {AB} is exactly half, not more", fs=24, ha="left", color=TERRA, fam=BF)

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
        rbox(c, x0, py0, 905, 330, ec=SAGE, fc=tint(SAGE, 0.12), lw=2.6, r=14)
        txt(c, x0 + 24, py0 + 38, "<think>", fs=21, ha="left", fam=TT, color=MUTED)
        for i, s in enumerate(THINK):
            txt(c, x0 + 24, py0 + 85 + 45 * i, s, fs=21, ha="left", fam=TT)
        if k >= 2:
            txt(c, x0 + 24, py0 + 85 + 45 * len(THINK), "</think>", fs=21, ha="left", fam=TT, color=MUTED)
        txt(c, x0 + 940, py0 + 40, "the same loop as before:", fs=24, ha="left", color=MUTED)
        txt(c, x0 + 940, py0 + 85, "one forward pass per token", fs=24, ha="left", color=MUTED)
    if k >= 2:
        cells(c, N_PROMPT + N_THINK - 1, 1, "mark", Y_B)
        ia = N_PROMPT + N_THINK
        cells(c, ia, N_ANS, "ans", Y_B)
        seg_label(c, ia, N_ANS, yl, f"{N_ANS}", color=INK)
        py0 = Y_B + CELL_H / 2 + 22
        txt(c, CW - 40, py0 + 175, ANSWER, fs=24, ha="right", fam=TT)
        txt(c, CW - 40, py0 + 228, "right, because the working", fs=24, ha="right", color=INK, fam=BF)
        txt(c, CW - 40, py0 + 272, "found the threshold first", fs=24, ha="right", color=MUTED)

    # cost: tokens the model writes, one forward pass each, on the cell scale above
    yb = 1290
    if k >= 3:
        txt(c, 40, yb - 70, "tokens each model writes:", fs=26, ha="left")
        for j, (lab, segs) in enumerate([("chat", [(N_ANS_CHAT, "ans")]),
                                         ("reasoning", [(N_THINK, "think"), (N_ANS, "ans")])]):
            y = yb + j * 82
            txt(c, X_CELLS - 30, y, lab, fs=25, ha="right")
            x = X_CELLS
            for n, kind in segs:
                fc, ec = (tint(SAGE, 0.35), SAGE) if kind == "think" else (tint(OCHRE, 0.45), OCHRE)
                c.ax.add_patch(Rectangle((x, y - 26), n * STEP - (STEP - CW_), 52, fc=fc, ec=ec, lw=2, zorder=4))
                x += n * STEP
            txt(c, x + 10, y, f"{sum(n for n, _ in segs)}", fs=25, ha="left")
        ratio = (N_THINK + N_ANS) / N_ANS_CHAT
        txt(c, 1000, yb, f"about {ratio:.0f} times the forward passes: the compute and the wait", fs=25, ha="left")
        txt(c, X_CELLS + (N_THINK + N_ANS) * STEP + 100, yb + 82, "but right; real traces: often thousands", fs=22,
            ha="left", color=MUTED)
        txt(c, X_CELLS, yb + 160, "worth it on multi-step maths, code and planning; little use for a one-word label",
            fs=23, ha="left", color=MUTED)
    progress(c, k, ["chat model", "reasoning: thinking", "reasoning: answer", "cost"], CW, CH, w=480)
    return c


if __name__ == "__main__":
    render(NAME, draw, [0, 1, 2, 3], [2600, 3200, 2800, 3000])
