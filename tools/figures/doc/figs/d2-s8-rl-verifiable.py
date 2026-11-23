"""S8 E.2 "Trained by rewarding the answer, not the steps": reinforcement learning with a checkable answer.

One question with a checkable answer: the coalition question of d2-s7-llm-reasoning-tokens (S8 E.1), same wording
and numbers, so the session has one example: 630 seats, party A 221, party B 94; does A + B have a majority? A + B =
315 is exactly half and a majority needs 316, so the known answer is No. The model samples four attempts (token
strips in the reasoning-figure grammar: working tokens sage, answer tokens ochre; lengths and wording illustrative);
a checker compares each final Yes / No with the known one; reward 1 or 0.
Each attempt's reward minus the group mean (0.5 here) says how its tokens are pushed: +0.5 more likely, -0.5 less
likely (the group-relative form used by DeepSeek-R1's GRPO; computed here). Nobody grades the working itself.

Frames: 1 the question and four sampled attempts; 2 the checker marks each final answer; 3 the update: reward minus
the group mean, arrows up / down on whole attempts.
Outputs d2-s8-rl-verifiable-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, SAGE, OCHRE, TERRA, TEAL, txt, rbox, arr, progress, render,
                              tint)

NAME = "d2-s8-rl-verifiable"
SEATS, A_, B_ = 630, 221, 94                    # as in d2-s7-llm-reasoning-tokens
NEED = SEATS // 2 + 1                           # a majority is MORE than half: 316
AB = A_ + B_
assert AB == SEATS // 2 == 315 and AB < NEED    # exactly half, one seat short
TRUE = "No"
Q = [f"Parliament has {SEATS} seats. Party A has {A_} and party B {B_}.",
     "Does a coalition of A and B have a majority?"]
# (working tokens, final answer); the checker reads the Yes / No before the colon
ATTEMPTS = [(14, "No: one seat short"), (5, f"Yes: {AB} seats"), (22, f"No: {AB} < {NEED}"),
            (9, f"Yes: {AB} is half of {SEATS}")]
R = np.array([1.0 if a.split(":")[0] == TRUE else 0.0 for _, a in ATTEMPTS])
ADV = R - R.mean()
CW, CH = 2900, 1300
YS = [470, 610, 750, 890]
XS0, CS = 330, 34
STEPS = ["sample attempts", "check the answers", "reinforce"]


def strip(c, y, n_think, n_ans=3):
    for k in range(n_think + n_ans):
        col = SAGE if k < n_think else OCHRE
        c.ax.add_patch(Rectangle((XS0 + k * CS, y - 22), CS, 44, fc=tint(col, 0.3), ec=col, lw=1.6, zorder=3))
    return XS0 + (n_think + n_ans) * CS


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "reasoning models: reward the checked answer, not the steps", fs=32, ha="left")
    rbox(c, 60, 130, 2780, 150, ec="#9a9a9a", fc="white", lw=2.6, r=16)
    txt(c, 90, 175, Q[0], fs=25, ha="left", fam=TT)
    txt(c, 90, 230, Q[1], fs=25, ha="left", fam=TT)
    txt(c, 2810, 230, f"known answer: {TRUE} ({AB} $<$ {NEED})", fs=23, ha="right", color=MUTED)
    txt(c, 60, 380, "four sampled attempts", fs=24, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((700, 368), 30, 24, fc=tint(SAGE, 0.3), ec=SAGE, lw=1.6))
    txt(c, 740, 380, "working", fs=22, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((940, 368), 30, 24, fc=tint(OCHRE, 0.3), ec=OCHRE, lw=1.6))
    txt(c, 980, 380, "final answer", fs=22, ha="left", color=MUTED)
    for k, (y, (n, ans)) in enumerate(zip(YS, ATTEMPTS)):
        txt(c, 60, y, f"attempt {k + 1}", fs=24, ha="left")
        xe = strip(c, y, n)
        txt(c, xe + 24, y, ans, fs=25, ha="left", fam=TT)
        if f >= 2:
            ok = R[k] == 1
            txt(c, 1680, y, r"$\checkmark$" if ok else r"$\times$", fs=40, color=SAGE if ok else TERRA)
            txt(c, 1860, y, f"{R[k]:.0f}", fs=28)
        if f >= 3:
            up = ADV[k] > 0
            txt(c, 2070, y, f"{ADV[k]:+.1f}", fs=28, color=SAGE if up else TERRA)
            if up:
                arr(c, (2230, y + 28), (2230, y - 30), color=SAGE, lw=5, head=30)
            else:
                arr(c, (2230, y - 30), (2230, y + 28), color=TERRA, lw=5, head=30)
            txt(c, 2275, y, "every token more likely" if up else "every token less likely", fs=23, ha="left",
                color=SAGE if up else TERRA)
    if f >= 2:
        txt(c, 1680, 380, "checker", fs=24, color=MUTED)
        txt(c, 1860, 380, "reward", fs=24, color=MUTED)
        txt(c, 1480, 1000, "a rule checks the final answer; nobody grades the working", fs=23, ha="left",
            color=MUTED)
    if f >= 3:
        txt(c, 2090, 380, "minus mean", fs=22, color=MUTED)
        txt(c, 1480, 1050, f"group mean = {R.mean():.1f}: above it, pushed up; below it, pushed down", fs=23,
            ha="left", color=MUTED)
    txt(c, 60, 1050, "attempt lengths and wording illustrative", fs=21, ha="left", color=MUTED)
    progress(c, f - 1, STEPS, CW, CH, w=560, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3000, 3200, 5000])
    print("rewards", R, "advantages", ADV)
