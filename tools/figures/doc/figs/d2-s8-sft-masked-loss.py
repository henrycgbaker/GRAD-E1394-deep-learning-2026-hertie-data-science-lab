"""S8 B.7 "Same loss, on the response only": supervised fine-tuning is the pretraining loss counted on the response.

The grammar and canvas logic of d2-s7-llm-next-token-training (input row, shifted target row, the model box, p and
-log p rows, the loss panel), on one SFT example in a chat template:
    <user> Classify: We will cut income tax for families. <assistant> economy <eot>
(toy word-level tokens; the role markers are special tokens). Inputs are tokens 1..11, targets tokens 2..12.
The prompt's targets (everything up to and including the <assistant> header) get the label -100, which PyTorch's
cross-entropy ignores; only "economy" and <eot> are scored, and the SFT loss is the mean of those two numbers.
p(economy) and p(<eot>) are softmax(logits) of hand-picked logits over a few candidates (shown to 2 decimals); the
-log p and the mean printed are computed from the shown values, so the slide's arithmetic adds up.

Frames: 1 the example as one token sequence; 2 inputs and targets shifted by one, one forward pass;
3 the prompt's targets masked (-100: no loss); 4 -log p on the two response positions, mean = the SFT loss.
Outputs: d2-s8-sft-masked-loss-1..4.png, .gif, static .png/.svg (= frame 4)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, OCHRE, TEAL, PLUM, GHOST, txt, token, width, rbox, tokstr,
                              model_box, arr, softmax, tint)
from d2_s8_figtools import render_trim

NAME = "d2-s8-sft-masked-loss"
SEQ = ["<user>", "Classify:", "We", "will", "cut", "income", "tax", "for", "families.", "<assistant>", "economy",
       "<eot>"]
INP, TGT = SEQ[:-1], SEQ[1:]
N_PROMPT = 9                                     # targets 0..8 belong to the prompt (up to the <assistant> header)
# the two scored positions: hand-picked logits over a few candidates
CAND = {9: (["economy", "welfare", "taxes", "Economy", "other"], [2.0, 1.1, 0.4, 0.2, 0.6]),
        10: (["<eot>", ".", "and", "policy", "other"], [2.6, 0.9, 0.1, -0.2, 0.5])}
P_SHOW = {j: round(float(softmax(z)[w.index(TGT[j])]), 2) for j, (w, z) in CAND.items()}
NLL = {j: round(float(-np.log(p)), 2) for j, p in P_SHOW.items()}
LOSS = round(float(np.mean(list(NLL.values()))), 2)

CW, CH = 3000, 1450
Y_NLL, Y_P, Y_TGT, Y_IN = 470, 560, 760, 1150
MY0, MY1 = 900, 1060
LX = 50
STEPS = ["the example", "shift by one", "mask the prompt", "score the response"]
FS = 24


def tw(c, s):
    return max(width(c, tokstr(s), FS) + 30, 70)


def slots(c):
    """Column centres packed by token width (column j holds input j and target j), identical in every frame."""
    ws = [max(tw(c, SEQ[j]), tw(c, SEQ[j + 1]) if j < 11 else 0) for j in range(12)]
    gap = (2930 - 300 - sum(ws)) / 11
    xs, x = [], 300
    for w in ws:
        xs.append(x + w / 2)
        x += w + gap
    return xs


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    XC = slots(c)
    MX0, MX1 = XC[0] - 110, XC[10] + 110
    # no title, notes or step strip: the slide says each step (S8 "Same loss, on the response only")

    # input row
    for j, s in enumerate(SEQ):
        kind = "ghost" if (j == 11 and f >= 2) else "ctx"
        token(c, XC[j], Y_IN, tw(c, s), s, kind=kind, fs=FS, h=56)
    txt(c, LX, Y_IN, "input" if f >= 2 else "text", fs=24, ha="left", color=MUTED)
    # who is speaking: brackets under the row
    yb = Y_IN + 58
    for x0, x1, col, lab in ((XC[0] - 60, XC[9] + 90, TEAL, "prompt"),
                             (XC[10] - 70, XC[11] + 50, PLUM, "response")):
        c.ax.plot([x0, x0, x1, x1], [yb, yb + 18, yb + 18, yb], color=col, lw=3, zorder=4)
        txt(c, (x0 + x1) / 2, yb + 56, lab, fs=22, color=col)

    if f == 1:
        xm = (XC[0] + XC[11]) / 2
        txt(c, xm, 470, "<user> Classify: We will cut income tax for families.", fs=30, fam=TT)
        txt(c, xm, 530, "<assistant> economy <eot>", fs=30, fam=TT)
        arr(c, (xm, 600), (xm, Y_IN - 60), color="#8a8a8a", lw=3.4, head=24)
        txt(c, xm + 24, (600 + Y_IN - 60) / 2, "chat template", fs=24, ha="left", color=MUTED)

    if f >= 2:                                      # targets shifted by one + the model
        txt(c, LX, Y_TGT, "target", fs=24, ha="left", color=MUTED)
        for j, s in enumerate(TGT):
            masked = f >= 3 and j < N_PROMPT
            token(c, XC[j], Y_TGT, tw(c, s), s, kind="ghost" if masked else "out", fs=FS, h=56)
            if masked:
                txt(c, XC[j], Y_TGT + 52, r"$-100$", fs=22, color=MUTED)
        if f == 2:
            for j in range(11):
                arr(c, (XC[j + 1] - 10, Y_IN - 34), (XC[j] + 12, Y_TGT + 34), color=OCHRE, lw=2.6, head=20, z=5)
        else:
            model_box(c, MX0, MY0, MX1 - MX0, MY1 - MY0, label="model", fs=30)
            for j in range(11):
                arr(c, (XC[j], Y_IN - 32), (XC[j], MY1 + 8), color="#8a8a8a", lw=2.6, head=18)
                arr(c, (XC[j], MY0 - 6), (XC[j], Y_TGT + 34), color=TEAL if j >= N_PROMPT else tint(TEAL, 0.35),
                    lw=2.6, head=18)
            txt(c, LX, (MY0 + MY1) / 2, "model", fs=24, ha="left", color=MUTED)
    if f >= 3:
        x0, x1 = XC[0] - 80, XC[N_PROMPT - 1] + 90
        y = Y_TGT - 60
        c.ax.plot([x0, x0, x1, x1], [y + 18, y, y, y + 18], color=MUTED, lw=3, zorder=4)
        txt(c, (x0 + x1) / 2, y - 34, "label $-100$: no loss", fs=26, color=INK)
        txt(c, (XC[9] + XC[10]) / 2, y - 34, "scored", fs=26, color=OCHRE)

    if f == 3:                                      # the scored cells, still to be filled: empty white cells
        txt(c, LX, Y_P - 6, r"$p(\mathrm{target})$", fs=24, ha="left", color=MUTED)
        txt(c, LX, Y_NLL - 10, r"$-\log\,p$", fs=26, ha="left", color=INK)
        for j in (9, 10):
            rbox(c, XC[j] - 70, Y_P - 36, 140, 60, ec="#cfcfcf", fc="white", lw=2.2, r=8)    # computed: empty white cell
            rbox(c, XC[j] - 70, Y_NLL - 40, 140, 60, ec="#cfcfcf", fc="white", lw=2.2, r=8)
        rbox(c, XC[1] - 60, 150, XC[7] - XC[1] + 120, 250, ec=GHOST, fc="white", lw=3.0, r=22, z=2, ls=(0, (5, 4)))
        txt(c, (XC[1] + XC[7]) / 2, 300, "$L = $ ???", fs=36, color=GHOST)
    if f >= 4:
        txt(c, LX, Y_P - 6, r"$p(\mathrm{target})$", fs=24, ha="left", color=MUTED)
        txt(c, LX, Y_NLL - 10, r"$-\log\,p$", fs=26, ha="left", color=INK)
        for j in (9, 10):
            txt(c, XC[j], Y_P - 6, f"{P_SHOW[j]:.2f}", fs=26)
            txt(c, XC[j], Y_NLL - 10, f"{NLL[j]:.2f}", fs=28)
        # the loss panel, above the (unscored) prompt columns
        rbox(c, XC[1] - 60, 150, XC[7] - XC[1] + 120, 250, ec=INK, fc="white", lw=3.5, r=22, z=2)
        xm = (XC[1] + XC[7]) / 2
        txt(c, xm, 205, "SFT loss", fs=27)
        txt(c, xm, 300, rf"$L = ({NLL[9]:.2f} + {NLL[10]:.2f})\ /\ 2 = {LOSS:.2f}$", fs=36)
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3, 4], [2600, 2600, 2800, 5000])
    print("p", P_SHOW, "nll", NLL, "loss", LOSS)
