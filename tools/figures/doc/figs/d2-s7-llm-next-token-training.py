"""S7 LLMs: pretraining as next-token prediction. "The label is the data."

One sentence, "the court overturned the ban <eos>". Inputs are tokens 1..5, targets the same tokens shifted
by one (2..6). The model reads all five inputs in ONE forward pass and returns a distribution over the
(toy, 7-token) vocabulary at every position; each position sees only the tokens to its left (causal mask).
Loss at position t = -log p(true next token); the training loss is their mean; perplexity = e^loss.

The distributions are softmax(logits) of fixed, hand-picked logits (an untrained toy model would not
produce sensible ones); p is shown to 2 decimals and the -log p, mean and perplexity printed on the
figure are computed from those shown values, so the arithmetic on the slide adds up.

Frames: 1 the text, tokenised; 2 inputs and shifted targets; 3 the model's distributions at every position;
4 the probability of the true next token; 5 -log p per position; 6 the mean = the loss, and perplexity.
Outputs: d2-s7-llm-next-token-training-1.png ... -6.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, OCHRE, TEAL, GHOST, txt, token, width, rbox, tokstr,
                              model_box, arr, hbars, softmax, tint)
from d2_s8_figtools import render_trim

NAME = "d2-s7-llm-next-token-training"
SEQ = ["the", "court", "overturned", "the", "ban", "<eos>"]
INP, TGT = SEQ[:-1], SEQ[1:]
VOCAB = ["the", "court", "overturned", "ban", "ruled", "law", "<eos>"]
Z = np.array([                                   # logits, one row per position (hand-picked)
    [-1.0, 1.2, -0.6, 0.9, -1.0, 1.0, -1.6],     # after "the"
    [0.2, -1.5, 0.9, -0.6, 1.7, -0.8, -0.9],     # after "the court"      (prefers "ruled")
    [2.1, -0.4, -1.6, 0.2, -1.2, 0.1, -0.5],     # after "... overturned"
    [-0.8, 0.5, -1.4, 1.2, -1.0, 1.4, -1.2],     # after "... the"         (prefers "law")
    [0.0, -1.3, -1.5, -0.9, -0.4, -0.6, 1.5],    # after "... ban"
])
P = np.array([softmax(z) for z in Z])
TI = [VOCAB.index(w) for w in TGT]
p_show = np.round(P[range(5), TI], 2)            # what the figure prints
nll = np.round(-np.log(p_show), 2)
LOSS = round(float(nll.mean()), 2)
PPL = round(float(np.exp(LOSS)), 1)

CW, CH = 2900, 1500
XC = [540 + 400 * j for j in range(6)]           # columns; column 5 holds only the final <eos> of the text
Y_NLL, Y_P, Y_TGT, Y_CH0, Y_IN = 200, 282, 380, 492, 1175
RH = 52
MX0, MY0, MX1, MY1 = 330, 895, 2310, 1075
LX = 60                                          # row labels
PX0, PY0, PX1, PY1 = 2370, 150, 2870, 1060        # loss panel
STEPS = ["the text", "shift by one", "predict", "score the target", "-log p", "average"]


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    # no title, no notes, no step strip: the slide says each step (S8 "Predict every next token")

    # input row (frame 1: the whole text; later the last token is only a target)
    tw = [max(width(c, tokstr(s), 27) + 40, 96) for s in SEQ]
    for j, s in enumerate(SEQ):
        if j == 5 and f >= 2:
            token(c, XC[j], Y_IN, tw[j], s, kind="ghost", fs=27)
        else:
            token(c, XC[j], Y_IN, tw[j], s, kind="ctx", fs=27)
        if j < 5 or f == 1:
            txt(c, XC[j], Y_IN + 58, rf"$t = {j + 1}$", fs=19, color=MUTED)
    txt(c, LX, Y_IN, "input" if f >= 2 else "text", fs=24, ha="left", color=MUTED)
    if f == 1:
        xm = (XC[0] + XC[5]) / 2
        txt(c, xm, 560, "the court overturned the ban", fs=40, fam=TT)
        arr(c, (xm, 700), (xm, Y_IN - 60), color="#8a8a8a", lw=3.4, head=24)
        txt(c, xm + 24, (700 + Y_IN - 60) / 2, "tokenise", fs=24, ha="left", color=MUTED)

    # targets: the same tokens, one to the left
    if f >= 2:
        txt(c, LX, Y_TGT, "target", fs=24, ha="left", color=MUTED)
        for j, s in enumerate(TGT):
            token(c, XC[j], Y_TGT, tw[j + 1], s, kind="out", fs=27)
            if f == 2:                                                # where each target comes from
                arr(c, (XC[j + 1] - 10, Y_IN - 36), (XC[j] + 12, Y_TGT + 36), color=OCHRE, lw=3.0, head=22)

    # model + distributions
    if f >= 3:
        model_box(c, MX0, MY0, MX1 - MX0, MY1 - MY0, label="model", fs=32)
        txt(c, LX, (MY0 + MY1) / 2, "model", fs=24, ha="left", color=MUTED)
        txt(c, LX, Y_CH0 + 3 * RH, r"$P(\mathrm{next})$", fs=26, ha="left", color=MUTED)
        for j in range(5):
            arr(c, (XC[j], Y_IN - 36), (XC[j], MY1 + 8), color="#8a8a8a", lw=3.0, head=22)
            arr(c, (XC[j], MY0 - 6), (XC[j], Y_CH0 + 6 * RH + 34), color=TEAL, lw=3.0, head=22)
            hbars(c, XC[j] - 195, Y_CH0, VOCAB, P[j], L=270, rh=RH, bh=34, fs=21, vfs=16, label_w=135,
                  mark=TI[j] if f >= 4 else None, mark_color="#8c8c8c", values=False)   # data: soft greyscale
    # p of the true token, and -log p
    if f >= 3:                                   # computed rows: empty white cells until their click
        txt(c, LX, Y_P, r"$p(\mathrm{target})$", fs=24, ha="left", color=MUTED)
        for j in range(5):
            if f >= 4:
                txt(c, XC[j], Y_P, f"{p_show[j]:.2f}", fs=26, color=INK)
            else:                                # computed cell: plain empty white cell
                rbox(c, XC[j] - 70, Y_P - 30, 140, 60, ec="#cfcfcf", fc="white", lw=2.2, r=8)
        txt(c, LX, Y_NLL, r"$-\log\,p$", fs=26, ha="left", color=INK)
        for j in range(5):
            if f >= 5:
                txt(c, XC[j], Y_NLL, f"{nll[j]:.2f}", fs=28, color=INK)
            else:
                rbox(c, XC[j] - 70, Y_NLL - 30, 140, 60, ec="#cfcfcf", fc="white", lw=2.2, r=8)

    # the loss
    if f == 5:                                   # the loss panel, still to be filled
        rbox(c, PX0, PY0, PX1 - PX0, 560, ec=GHOST, fc="white", lw=3.0, r=22, z=2, ls=(0, (5, 4)))
        txt(c, (PX0 + PX1) / 2, PY0 + 330, "$L = $ ???", fs=40, color=GHOST)
    if f >= 6:
        rbox(c, PX0, PY0, PX1 - PX0, 560, ec=INK, fc="white", lw=3.5, r=22, z=2)
        xm = (PX0 + PX1) / 2
        txt(c, xm, PY0 + 70, "loss = the mean", fs=28)
        terms = [f"{v:.2f}" for v in nll]
        txt(c, xm, PY0 + 160, "(" + " + ".join(terms[:3]), fs=22, color=MUTED)
        txt(c, xm, PY0 + 212, "+ " + " + ".join(terms[3:]) + ") / 5", fs=22, color=MUTED)
        txt(c, xm, PY0 + 330, rf"$L = {LOSS:.2f}$", fs=40)
        txt(c, xm, PY0 + 450, "perplexity", fs=24, color=MUTED)
        txt(c, xm, PY0 + 520, rf"$e^L = {PPL:.1f}$", fs=34)
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3, 4, 5, 6], [2600, 2600, 2600, 2400, 2400, 5000])
    print("p", p_show, "nll", nll, "loss", LOSS, "ppl", PPL)
