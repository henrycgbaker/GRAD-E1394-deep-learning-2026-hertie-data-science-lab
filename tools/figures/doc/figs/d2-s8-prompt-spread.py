"""S8 F.5 "Same task, same model, different wording, different answers": accuracy over meaning-preserving prompts.

SCHEMATIC, labelled so on the figure: 20 accuracies drawn once from a seeded normal (mean 0.72, sd 0.08, clipped to
0.45-0.92) stand for 20 rewordings of one classification prompt (separator, capitals, label order, spacing). They are
not measurements; the outline's preferred version (computed on ds01 with a small open instruct model on a public
labelled set) has not been run. The real magnitude can be larger (verified, arXiv 2310.11324 abstract):
Sclar et al. 2024 (ICLR) report "performance differences of up to 76 accuracy points when evaluated using LLaMA-2-13B"
from formatting changes alone.
Frames: 1 the prompt you wrote and its accuracy (one dot); 2 + 19 rewordings as a dot strip, three of them
labelled; 3 the spread, min to max, computed.
Outputs d2-s8-prompt-spread-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, TERRA, BLUE, txt, rbox, arr, progress, render)

NAME = "d2-s8-prompt-spread"
rng = np.random.default_rng(11)
ACC = np.clip(rng.normal(0.72, 0.08, 20), 0.45, 0.92).round(2)
MINE = 0
CW, CH = 2800, 1150
X0, X1, Y = 200, 2600, 660
A0, A1 = 0.40, 1.00
STEPS = ["your prompt", "20 rewordings", "the spread"]


def xa(a):
    return X0 + (a - A0) / (A1 - A0) * (X1 - X0)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "same task, same model, reworded prompts: different accuracy", fs=32, ha="left")
    txt(c, CW - 40, 140, "schematic: values drawn to illustrate, not measured", fs=22, ha="right", color=TERRA)
    # axis
    c.ax.plot([X0, X1], [Y + 60, Y + 60], color=INK, lw=2.6)
    for a in np.arange(0.4, 1.01, 0.1):
        c.ax.plot([xa(a)] * 2, [Y + 60, Y + 74], color=INK, lw=2.4)
        txt(c, xa(a), Y + 110, f"{a:.1f}", fs=22, color=MUTED)
    txt(c, (X0 + X1) / 2, Y + 165, "accuracy on the same labelled sentences", fs=24, color=MUTED)
    # the prompt you wrote
    rbox(c, 60, 210, 1250, 130, ec="#9a9a9a", fc="white", lw=2.6, r=14)
    txt(c, 90, 250, "Classify the policy domain of the sentence.", fs=24, ha="left", fam=TT)
    txt(c, 90, 300, "Sentence: {text}  Label:", fs=24, ha="left", fam=TT)
    # beeswarm: each dot takes the smallest vertical offset that keeps it clear of the dots already placed
    placed = []
    jit = np.zeros(len(ACC))
    for k in sorted([i for i in range(len(ACC)) if i != MINE], key=lambda i: ACC[i]) + [MINE]:
        for dy in (0, -42, -84, -126, -168, -210):
            if all((xa(ACC[k]) - x) ** 2 + (dy - y) ** 2 >= 40 ** 2 for x, y in placed):
                break
        jit[k] = dy
        placed.append((xa(ACC[k]), dy))
    if f >= 2:
        for k, a in enumerate(ACC):
            if k != MINE:
                c.ax.plot([xa(a)], [Y + jit[k]], "o", ms=18, color="#8a8a8a", mec="white", mew=2, zorder=4)
        txt(c, 1400, 250, "19 rewordings a reader would call the same:", fs=23, ha="left", color=MUTED)
        txt(c, 1400, 300, "Label: or label:,  ' - ' in place of ':',", fs=22, ha="left", fam=TT, color=MUTED)
        txt(c, 1400, 340, "the labels listed in another order, ...", fs=22, ha="left", color=MUTED)
    ym = Y + jit[MINE]                          # same pixels in every frame
    c.ax.plot([xa(ACC[MINE])], [ym], "o", ms=24, color=BLUE, mec="white", mew=2.5, zorder=6)
    txt(c, xa(ACC[MINE]), Y - 250, f"the prompt you wrote: {ACC[MINE]:.2f}", fs=24, color=BLUE)
    arr(c, (xa(ACC[MINE]), Y - 225), (xa(ACC[MINE]), ym - 26), color=BLUE, lw=2.6, head=18)
    if f >= 3:
        lo, hi = ACC.min(), ACC.max()
        yb = Y + 230
        c.ax.plot([xa(lo), xa(lo), xa(hi), xa(hi)], [yb - 18, yb, yb, yb - 18], color=TERRA, lw=3.4)
        txt(c, (xa(lo) + xa(hi)) / 2, yb + 40, f"spread: {lo:.2f} to {hi:.2f}, {round(100 * (hi - lo)):.0f} points",
            fs=26, color=TERRA)
        txt(c, 60, yb + 110, "Sclar et al. 2024: formatting alone moved accuracy by up to 76 points (LLaMA-2-13B)",
            fs=22, ha="left", color=MUTED)
    progress(c, f - 1, STEPS, CW, CH, w=560, fs=20, y=CH - 80)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3000, 3500, 5000])
    print("accuracies", ACC.tolist(), "| min", ACC.min(), "max", ACC.max())
