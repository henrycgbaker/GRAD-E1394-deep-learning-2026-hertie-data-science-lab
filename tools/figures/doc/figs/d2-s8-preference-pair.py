"""S8 B.9 "Judging is easier than writing": one preference comparison, and the two ways it is used.

The pair is the one in d2-s8-preference-margin (same prompt and answers), so B.9 and B.10 read as one example.
Answers are illustrative, written for the figure. Routes as described in the lecture (10_llms-the-model.qmd,
"(3): preference tuning"): RLHF trains a reward model on the comparisons and optimises the chat model against it
with RL (PPO), with a KL penalty that keeps it close to the SFT model; DPO (Rafailov et al. 2023) skips the reward
model and updates the model on the pairs directly.

Frames: 1 the prompt and two answers from the SFT model; 2 a person picks the better one (one comparison = one
training example); 3 the two routes from thousands of comparisons: reward model + RL (RLHF) and DPO.
Outputs d2-s8-preference-pair-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Circle, Arc
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, TEAL, SAGE, TERRA, PLUM, OCHRE, txt, rbox, arr, model_box,
                              tint)
from d2_s8_figtools import render_trim

NAME = "d2-s8-preference-pair"
CW, CH = 2800, 1400
STEPS = ["two answers", "a person picks", "two routes"]


def card(c, x0, y0, w, h, head, lines, ec, fc="white", lw=3.2, hc=INK):
    rbox(c, x0, y0, w, h, ec=ec, fc=fc, lw=lw, r=18)
    txt(c, x0 + 30, y0 + 42, head, fs=24, ha="left", color=hc)
    for k, s in enumerate(lines):
        txt(c, x0 + 30, y0 + 100 + 48 * k, s, fs=25, ha="left", fam=TT)


def person(c, x, y, col=INK):
    c.ax.add_patch(Circle((x, y - 38), 26, fc="white", ec=col, lw=3.6, zorder=6))
    c.ax.add_patch(Arc((x, y + 40), 100, 90, theta1=180, theta2=360, ec=col, lw=3.6, zorder=6))


def step_box(c, x0, y, w, head, sub, col):
    rbox(c, x0, y - 75, w, 150, ec=col, fc=tint(col, 0.12), lw=3.4, r=18)
    txt(c, x0 + w / 2, y - 22, head, fs=26)
    txt(c, x0 + w / 2, y + 30, sub, fs=21, color=MUTED)


def routes(c):
    """Frame 3, its own figure on the same canvas (one idea per figure): two routes from the comparisons."""
    y1, y2 = 260, 560
    xs = 60
    step_box(c, xs, y1, 520, "comparisons", "thousands of (A, B, pick)", "#8a8a8a")
    step_box(c, xs, y2, 520, "comparisons", "the same pairs", "#8a8a8a")
    arr(c, (xs + 540, y1), (720, y1), color="#4a4a4a", lw=4, head=26)
    step_box(c, 740, y1, 640, "reward model", "learns to score any answer", OCHRE)
    arr(c, (1400, y1), (1530, y1), color="#4a4a4a", lw=4, head=26)
    step_box(c, 1550, y1, 560, "RL (PPO)", "write, score, update", TEAL)
    txt(c, 2150, y1, "RLHF", fs=28, ha="left", color=INK)
    arr(c, (xs + 540, y2), (1530, y2), color="#4a4a4a", lw=4, head=26)
    step_box(c, 1550, y2, 560, "DPO", "update on the pairs", PLUM)
    txt(c, 2150, y2, "no reward model", fs=24, ha="left", color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    # no title, notes or step strip: the slide carries them
    if f >= 3:
        routes(c)
        return c
    txt(c, 60, 140, "prompt:", fs=24, ha="left", color=MUTED)
    txt(c, 250, 140, "Explain to a voter what the ruling means.", fs=26, ha="left", fam=TT)
    picked = f >= 2
    card(c, 60, 200, 1270, 230, "answer A (from the SFT model)",
         ["The court struck down the ban,", "so it no longer applies."],
         ec=SAGE if picked else "#8a8a8a", lw=4.6 if picked else 3.0, fc=tint(SAGE, 0.10) if picked else "white")
    card(c, 1470, 200, 1270, 230, "answer B (from the SFT model)",
         ["The ruling renders the prohibition", "void ab initio."], ec=TERRA if picked else "#8a8a8a",
         fc="white")
    if picked:
        person(c, 1400, 560)
        txt(c, 1400, 650, "a person picks A", fs=26)
        arr(c, (1340, 540), (1000, 445), color=SAGE, lw=3.6, head=26)
        txt(c, 60 + 1270 - 30, 242, r"$\checkmark$ preferred", fs=26, ha="right", color=SAGE)
        txt(c, 1470 + 1270 - 30, 242, "rejected", fs=26, ha="right", color=TERRA)
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3], [2800, 3000, 5000])
