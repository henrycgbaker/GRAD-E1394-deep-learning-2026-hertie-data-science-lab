"""S8 B.10 "What the loss does: widen the margin, stay close". DPO on one preference pair.

Numbers from the DPO snippet in the lecture (10_llms-in-use.qmd, Go deeper "reward model, RLHF objective, DPO"):
beta = 0.1; summed log-probabilities of the preferred answer y_w and the rejected answer y_l, under the model being
trained (pi) and the frozen reference (the SFT model): pi_w = ref_w = -12, pi_l = ref_l = -11 at the start.
    margin m = beta * ((pi_w - ref_w) - (pi_l - ref_l)),   loss = -log sigmoid(m)
    d loss / d pi_w = -beta * sigmoid(-m),   d loss / d pi_l = +beta * sigmoid(-m)     (-0.05 / +0.05 at m = 0)
Training is simulated here by plain gradient descent on the two log-probabilities (learning rate 10; a toy: in a
real model the step moves the weights, and the log-probabilities follow). The script runs until the margin first
reaches 1.5 and prints the step count. Every number on the figure is computed by this script.

Frames (one canvas): 1 the pair and the four log-probabilities, equal at the start;
2 margin 0, loss log 2 = 0.69: the dot at 0 on the curve -log sigmoid(m);
3 one gradient step: gradients -0.05 / +0.05, preferred up, rejected down;
4 after training: margin 1.5, loss on the flat part of the curve, the push (beta * sigmoid(-m)) has faded.
Outputs d2-s8-preference-margin-1..4.png, .gif, .png/.svg (= frame 4)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, TEAL, SAGE, TERRA, txt, rbox, arr, progress, render, tint)

NAME = "d2-s8-preference-margin"
BETA, LR = 0.1, 10.0
REF_W, REF_L = -12.0, -11.0


def sig(x):
    return 1 / (1 + np.exp(-x))


def margin(pw, pl):
    return BETA * ((pw - REF_W) - (pl - REF_L))


# simulate
STATES = [(REF_W, REF_L)]
pw, pl = REF_W, REF_L
while margin(pw, pl) < 1.5:
    g = BETA * sig(-margin(pw, pl))
    pw, pl = pw + LR * g, pl - LR * g
    STATES.append((pw, pl))
N_STEPS = len(STATES) - 1
SHOW = {1: STATES[0], 2: STATES[0], 3: STATES[1], 4: STATES[-1]}

CW, CH = 2900, 1450
# left panel: log-probability axis
AX_X, AX_Y0, AX_Y1 = 260, 430, 1160           # axis x; y of logp = -2 (top) and -20 (bottom)
LP_TOP, LP_BOT = -2.0, -20.0
COL_W, COL_L = 600, 1200                      # x of the preferred / rejected columns
# right panel: the loss curve
CX0, CX1, CY0, CY1 = 1640, 2780, 470, 1080    # plot box (y0 top)
M_MIN, M_MAX, Y_MAX = -1.0, 4.0, 1.4
STEPS = ["the pair", "margin and loss", "one step", "after training"]


def yl(lp):
    return AX_Y0 + (LP_TOP - lp) / (LP_TOP - LP_BOT) * (AX_Y1 - AX_Y0)


def cx(m):
    return CX0 + (m - M_MIN) / (M_MAX - M_MIN) * (CX1 - CX0)


def cy(v):
    return CY1 - v / Y_MAX * (CY1 - CY0)


def dot(c, x, y, col, filled=True, r=20):
    c.ax.add_patch(Circle((x, y), r, fc=col if filled else "white", ec=col, lw=3.4, zorder=6))


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "preference tuning (DPO): widen the margin, stay close to the reference", fs=32, ha="left")
    # the pair
    txt(c, 60, 150, "prompt:", fs=24, ha="left", color=MUTED)
    txt(c, 330, 150, "Explain to a voter what the ruling means.", fs=25, ha="left", fam=TT)
    txt(c, 60, 205, "preferred:", fs=24, ha="left", color=SAGE)
    txt(c, 330, 205, "The court struck down the ban, so it no longer applies.", fs=25, ha="left", fam=TT)
    txt(c, 60, 260, "rejected:", fs=24, ha="left", color=TERRA)
    txt(c, 330, 260, "The ruling renders the prohibition void ab initio.", fs=25, ha="left", fam=TT)

    # left: log-probability axis
    pw, pl = SHOW[f]
    c.ax.plot([AX_X, AX_X], [AX_Y0 - 30, AX_Y1 + 10], color=INK, lw=2.6, zorder=2)
    for v in (-2, -5, -10, -15, -20):
        c.ax.plot([AX_X - 12, AX_X], [yl(v)] * 2, color=INK, lw=2.4)
        txt(c, AX_X - 22, yl(v), f"${v}$", fs=21, ha="right", color=MUTED)
    txt(c, AX_X - 150, (AX_Y0 + AX_Y1) / 2, "log-probability of the whole answer", fs=22, color=MUTED, rotation=90)
    txt(c, AX_X + 10, AX_Y0 - 70, "more likely", fs=21, ha="left", color=MUTED)
    for x, lab, col, ref, cur in ((COL_W, "preferred", SAGE, REF_W, pw), (COL_L, "rejected", TERRA, REF_L, pl)):
        txt(c, x, AX_Y1 + 70, lab, fs=26, color=col)
        dot(c, x - 70, yl(ref), "#8a8a8a", filled=False)
        txt(c, x - 80, AX_Y1 + 120, "reference", fs=20, color=MUTED, ha="right")
        txt(c, x + 60, AX_Y1 + 120, "model", fs=20, color=MUTED, ha="left")
        txt(c, x - 110, yl(ref), f"${ref:.0f}$", fs=22, ha="right", color=MUTED)
        if abs(cur - ref) > 1.0:
            arr(c, (x + 70, yl(ref)), (x + 70, yl(cur) + (22 if cur > ref else -22)), color=col, lw=3.6, head=24)
        dot(c, x + 70, yl(cur), col)
        txt(c, x + 110, yl(cur), f"${cur:.1f}$" if abs(cur - round(cur)) > 0.04 else f"${cur:.0f}$", fs=24,
            ha="left", color=INK)
    if f == 1:
        txt(c, (CX0 + CX1) / 2, (CY0 + CY1) / 2 - 30, "at the start the model is the reference", fs=26, color=INK)
        txt(c, (CX0 + CX1) / 2, (CY0 + CY1) / 2 + 20, "reference = the frozen SFT model", fs=23, color=MUTED)

    # right: the loss curve
    if f >= 2:
        m = margin(pw, pl)
        L = -np.log(sig(m))
        push = BETA * sig(-m)
        c.ax.plot([CX0, CX1 + 30], [CY1, CY1], color=INK, lw=2.6)
        c.ax.plot([cx(0), cx(0)], [CY1 + 10, CY0 - 30], color=INK, lw=2.6)
        for v in (-1, 0, 1, 2, 3, 4):
            c.ax.plot([cx(v)] * 2, [CY1, CY1 + 12], color=INK, lw=2.4)
            txt(c, cx(v), CY1 + 40, f"${v}$", fs=21, color=MUTED)
        for v in (0.5, 1.0):
            c.ax.plot([cx(0) - 12, cx(0)], [cy(v)] * 2, color=INK, lw=2.4)
            txt(c, cx(0) - 22, cy(v), f"${v:.1f}$", fs=21, ha="right", color=MUTED)
        txt(c, (CX0 + CX1) / 2, CY1 + 95, "margin " + r"$m$", fs=24, color=INK)
        txt(c, cx(0) + 20, CY0 - 50, r"loss $= -\log\,\sigma(m)$", fs=26, ha="left")
        mm = np.linspace(M_MIN, M_MAX, 300)
        c.ax.plot(cx(mm), cy(-np.log(sig(mm))), color=TEAL, lw=4, zorder=3)
        c.ax.plot([cx(m)], [cy(L)], "o", ms=20, color=INK, mec="white", mew=2.5, zorder=6)
        # read-out under the plot
        yr = CY1 + 170
        dw, dl = pw - REF_W + 0.0, pl - REF_L + 0.0
        txt(c, CX0, yr, rf"$m = 0.1 \times ({dw:.1f} - ({dl:.1f})) = {m:.2f}$".replace("(-0.0)", "0.0"), fs=25,
            ha="left")
        txt(c, CX0, yr + 60, rf"loss $= {L:.2f}$", fs=25, ha="left")
        txt(c, CX0 + 360, yr + 60, rf"push $= \beta\,\sigma(-m) = {push:.3f}$", fs=25, ha="left",
            color=INK if f == 4 else MUTED)
        if f == 2:
            txt(c, cx(m) + 40, cy(L) - 40, r"$\log 2 = 0.69$", fs=24, ha="left")
    if f == 3:
        arr(c, (COL_W + 70, yl(pw) - 26), (COL_W + 70, yl(pw) - 130), color=SAGE, lw=3.6, head=24)
        txt(c, COL_W + 70, yl(pw) - 165, r"gradient $-0.05$: up", fs=22, color=SAGE)
        arr(c, (COL_L + 70, yl(pl) + 26), (COL_L + 70, yl(pl) + 130), color=TERRA, lw=3.6, head=24)
        txt(c, COL_L + 70, yl(pl) + 165, r"gradient $+0.05$: down", fs=22, color=TERRA)
    if f == 4:
        txt(c, cx(1.1), cy(0.80), f"after {N_STEPS} steps:", fs=23, ha="left")
        txt(c, cx(1.1), cy(0.69), "the curve flattens,", fs=23, ha="left")
        txt(c, cx(1.1), cy(0.58), "the push fades", fs=23, ha="left")
    progress(c, f - 1, STEPS, CW, CH, w=470, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], [3000, 3000, 3000, 5000])
    for f, (a, b) in SHOW.items():
        m = margin(a, b)
        print(f, "pi_w %.2f pi_l %.2f margin %.3f loss %.3f push %.4f" % (a, b, m, -np.log(sig(m)), BETA * sig(-m)))
    print("steps", N_STEPS)
