"""S9 LLMs in use: few-shot is fragile. Which 5 examples, and in which order, moves the score.

ILLUSTRATIVE, simulated (the session notebook has no such run yet; replace DRAWS with measured dev macro-F1 when
it does). Toy mechanism, seed 2: a pool of 70 short training sentences, 10 per Manifesto domain; each of 20 draws
takes 5 of them at random, in random order, and scores
    macro-F1 = 0.52 + 0.045 x (domains shown) - 0.10 x [one domain 3+ times] - 0.05 x [last two alike] + N(0, 0.02)
i.e. showing more of the label set helps, a majority label and a repeated last label hurt (the majority-label and
recency biases reported by Zhao et al., 2021, "Calibrate before use"). The zero-shot line, 0.58, is the
zero-shot rung of d2-s7-llm-adaptation-ladder (also illustrative).

Main: 1 zero-shot and one draw  2 all 20 draws  3 the spread and the draws below zero-shot.
Alt (d2-s9-fewshot-spread-alt): the 20 draws as rows, sorted by score, each with its 5 example chips in prompt
order (coloured by domain), so "which examples, in which order" is visible. 1 the rows  2 best and worst marked.
Outputs: d2-s9-fewshot-spread-1.png ... -3.png, .gif, static .png/.svg (= last); same for -alt."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, BLUE, PLUM, TEAL, OCHRE, SAGE, TERRA, DARK, txt, rbox, progress,
                              render, tint, width)

NAME = "d2-s9-fewshot-spread"
DOM = ["external relations", "freedom and democracy", "political system", "economy", "welfare and quality of life",
       "fabric of society", "social groups"]
ABBR = ["ext", "free", "pol", "eco", "wel", "fab", "soc"]
DCOL = [BLUE, PLUM, TEAL, OCHRE, SAGE, TERRA, "#8a8a8a"]
ZERO = 0.58

rng = np.random.default_rng(2)
POOL = np.repeat(np.arange(7), 10)
EX, DRAWS = [], []
for _ in range(20):
    ex = POOL[rng.choice(70, 5, replace=False)]           # 5 examples, already in a random order
    cov = len(set(ex))
    maj = np.bincount(ex, minlength=7).max() >= 3
    rec = ex[-1] == ex[-2]
    EX.append(ex)
    DRAWS.append(0.52 + 0.045 * cov - 0.10 * maj - 0.05 * rec + rng.normal(0, 0.02))
EX, DRAWS = np.array(EX), np.array(DRAWS)
BELOW = int((DRAWS < ZERO).sum())
assert BELOW == 3

CW, CH = 2400, 1000
AX0, AX1, AY = 200, 2200, 620                              # the macro-F1 axis
LO, HI = 0.45, 0.85
R = 22
STEPS = ["one draw", "20 draws", "the spread"]


def X(v):
    return AX0 + (v - LO) / (HI - LO) * (AX1 - AX0)


def stack(vals):
    """Dot-plot stacking: a dot rises until it no longer overlaps one already placed."""
    pos = []
    for i in np.argsort(vals):
        x, lvl = X(vals[i]), 0
        while any(abs(x - px) < 2 * R + 3 and pl == lvl for px, pl, _ in pos):
            lvl += 1
        pos.append((x, lvl, i))
    return pos


POS = stack(DRAWS)
FIRST = min((p for p in POS if p[1] == 0), key=lambda p: abs(DRAWS[p[2]] - np.median(DRAWS)))[2]   # frame 1's draw


def axis(c):
    c.ax.plot([AX0, AX1], [AY, AY], color="#555555", lw=2.6, zorder=3)
    for v in np.arange(0.45, 0.851, 0.05):
        c.ax.plot([X(v), X(v)], [AY, AY + 14], color="#555555", lw=2.2, zorder=3)
        txt(c, X(v), AY + 48, f"{v:.2f}", fs=22, color=MUTED)
    txt(c, (AX0 + AX1) / 2, AY + 110, "macro-F1 on the dev set", fs=25, color=INK)
    c.ax.plot([X(ZERO)] * 2, [AY - 420, AY], color="#555555", lw=2.8, ls=(0, (6, 4)), zorder=2)
    txt(c, X(ZERO) - 14, AY - 400, f"zero-shot {ZERO:.2f}", fs=24, ha="right", color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "few-shot is fragile: which examples, in which order", fs=34, ha="left")
    txt(c, 40, 125, "each dot: one prompt with 5 worked examples drawn from the training pool", fs=23, ha="left",
        color=MUTED)
    txt(c, CW - 40, 70, "illustrative: simulated", fs=23, ha="right", color=TERRA)
    axis(c)
    show = [p for p in POS if p[2] == FIRST] if f == 1 else POS
    for x, lvl, i in show:
        y = AY - R - 6 - lvl * (2 * R + 4)
        below = f >= 3 and DRAWS[i] < ZERO
        c.ax.add_patch(Circle((x, y), R, fc=DARK if not below else "white", ec=TERRA if below else "white",
                              lw=3.6 if below else 1.5, zorder=5))
    if f == 1:
        x, lvl, _ = show[0]
        y = AY - R - 6 - lvl * (2 * R + 4)
        txt(c, x, y - 70, f"one draw: {DRAWS[FIRST]:.2f}", fs=24)
    if f >= 2:
        txt(c, X(HI) - 10, AY - 400, "20 draws and orders of 5 examples", fs=24, ha="right", color=INK)
    if f >= 3:
        y = AY - 300
        a, b = X(DRAWS.min()), X(DRAWS.max())
        c.ax.plot([a, a, b, b], [y + 18, y, y, y + 18], color=INK, lw=2.6, zorder=4)
        txt(c, (a + b) / 2 + 160, y - 34, f"{DRAWS.min():.2f} to {DRAWS.max():.2f} from the examples alone", fs=24)
        txt(c, X(ZERO) - 14, AY - 360, f"{BELOW} of 20 below it", fs=23, ha="right", color=TERRA)
    progress(c, f - 1, STEPS, CW, CH, w=420, fs=20, y=CH - 110)
    return c


# ---------------------------------------------------------------- alt: the draws as rows of example chips
ACW, ACH = 2400, 1600
ORDER = np.argsort(-DRAWS)                                  # best first
RY0, RH = 230, 54
CX0, CWD = 140, 104                                         # chip column
SX0, SX1 = 900, 2280                                        # score axis


def SX(v):
    return SX0 + (v - LO) / (HI - LO) * (SX1 - SX0)


def draw_alt(f):
    c = Canvas(ACW, ACH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "the same task, 20 choices of 5 worked examples", fs=34, ha="left")
    txt(c, ACW - 40, 70, "illustrative: simulated", fs=23, ha="right", color=TERRA)
    txt(c, CX0 + 2.5 * CWD, RY0 - 70, "examples, in prompt order", fs=24)
    txt(c, SX(ZERO), RY0 - 70, f"zero-shot {ZERO:.2f}", fs=24)
    ybot = RY0 + 19 * RH + 40
    for v in np.arange(0.5, 0.851, 0.05):
        c.ax.plot([SX(v)] * 2, [RY0 - 30, ybot], color="#ececec", lw=1.6, zorder=1)
        txt(c, SX(v), ybot + 36, f"{v:.2f}", fs=21, color=MUTED)
    c.ax.plot([SX(ZERO)] * 2, [RY0 - 30, ybot], color="#555555", lw=2.8, ls=(0, (6, 4)), zorder=2)
    txt(c, (SX0 + SX1) / 2, ybot + 86, "macro-F1 on the dev set", fs=24)
    mark = {ORDER[0]: "best", ORDER[-1]: "worst"} if f >= 2 else {}
    for r, i in enumerate(ORDER):
        y = RY0 + r * RH
        dim = f >= 2 and i not in mark
        for k, d in enumerate(EX[i]):
            x = CX0 + k * CWD
            fc = tint(DCOL[d], 0.18 if dim else 0.4)
            rbox(c, x, y - 20, CWD - 12, 40, ec=tint(DCOL[d], 0.4) if dim else DCOL[d], fc=fc, lw=2.2, r=6, z=3)
            txt(c, x + (CWD - 12) / 2, y + 1, ABBR[d], fs=19, color="#9a9a9a" if dim else INK)
        below = DRAWS[i] < ZERO
        c.ax.plot([SX(LO + 0.05), SX(DRAWS[i])], [y, y], color="#e2e2e2", lw=2, zorder=2)
        c.ax.add_patch(Circle((SX(DRAWS[i]), y), 15, fc="white" if below else (GHOSTC if dim else DARK),
                              ec=TERRA if below else "white", lw=3 if below else 1, zorder=4))
        if i in mark:
            txt(c, SX(DRAWS[i]) + 34, y, f"{mark[i]}: {DRAWS[i]:.2f}", fs=21, ha="left")
    # legend: the domains
    for d in range(7):
        ly, x = (ACH - 170, 40) if d == 0 else (ACH - 100, 40) if d == 4 else (ly, x)
        rbox(c, x, ly - 18, 70, 36, ec=DCOL[d], fc=tint(DCOL[d], 0.4), lw=2, r=6)
        txt(c, x + 35, ly, ABBR[d], fs=18)
        txt(c, x + 82, ly, DOM[d], fs=19, ha="left", color=MUTED)
        x += 82 + width(c, DOM[d], 19) + 40
    if f >= 2:
        txt(c, CX0 + 5 * CWD + 20, RY0 + 19 * RH, "3 of one domain,\nlast two alike", fs=20, ha="left",
            color=TERRA, linespacing=1.2)
        txt(c, CX0 + 5 * CWD + 20, RY0, "5 domains\nshown", fs=20, ha="left", color=INK, linespacing=1.2)
    return c


GHOSTC = "#c4c4c4"

if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], 2600, hold=5000)
    render(NAME + "-alt", draw_alt, [1, 2], 2600, hold=5000)
    print("draws", DRAWS.round(2), "below", BELOW, "range", DRAWS.min().round(2), DRAWS.max().round(2),
          "best", [ABBR[d] for d in EX[ORDER[0]]], "worst", [ABBR[d] for d in EX[ORDER[-1]]])
