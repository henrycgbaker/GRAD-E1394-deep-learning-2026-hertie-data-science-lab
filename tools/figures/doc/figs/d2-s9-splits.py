"""S9 LLMs in use: prompt iteration is training, so split the hand-coded items before looking at any output.

400 hand-coded manifesto sentences as cells (eval-design grid style: SAGE = the rare class, grey = other; the
10% rare-class share and the cell positions are a fixed random draw, seed 5, for texture only). They are split
once, before any prompt is written: 100 dev, 300 test. Everything that is chosen by watching a score (few-shot
examples, prompt wording, LoRA settings) is chosen on dev; the test set is scored once, at the end.
Dev is BLUE (where things are tuned, like trained weights), test INK.

Frames: 1 the 400 hand-coded items  2 split: 100 dev, 300 test  3 dev: everything is chosen here
4 test: scored once, at the end.
Outputs: d2-s9-splits-1.png ... -4.png, .gif, and the static .png/.svg (= frame 4 without the progress bar,
cropped, so it reads small on C9)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import Canvas, OUT, INK, MUTED, BLUE, SAGE, GHOST, BF, txt, arr, rbox, progress, render, tint

NAME = "d2-s9-splits"
rng = np.random.default_rng(5)
RARE = np.zeros(400, bool)
RARE[rng.choice(400, 40, replace=False)] = True     # 10% rare class, as in the eval-design example

CW, CH = 2100, 1300
ROWS, S = 10, 44
NDEV = 10                                           # dev = first 10 columns = 100 items
X0, GAP, YG = 90, 110, 290
XT = X0 + NDEV * S + GAP                            # test block left edge
STEPS = ["400 items", "split", "dev", "test"]


def block(c, x0, ncols, k0, on=True):
    for j in range(ncols):
        for i in range(ROWS):
            k = k0 + j * ROWS + i
            fc = SAGE if RARE[k] else "#e6e6e6"
            if not on:
                fc = tint(SAGE, 0.4) if RARE[k] else "#f1f1f1"
            c.ax.add_patch(Rectangle((x0 + j * S, YG + i * S), S, S, fc=fc, ec="white", lw=2.0, zorder=3))


def draw(f, prog=True):
    c = Canvas(CW, CH if prog else CH - 150)
    c.fig.canvas.draw()
    txt(c, 50, 70, "400 hand-coded sentences, split before any prompt is written", fs=34, ha="left")
    block(c, X0, NDEV, 0)
    block(c, XT, 30, 100)
    xd1, xt1, yb = X0 + NDEV * S, XT + 30 * S, YG + ROWS * S
    if f == 1:
        txt(c, (X0 + xt1) / 2, YG - 50, "400 items, each with a human label", fs=30, color=MUTED)
    if f >= 2:
        rbox(c, X0 - 12, YG - 12, NDEV * S + 24, ROWS * S + 24, ec=BLUE, fc="none", lw=6, r=10, z=5)
        rbox(c, XT - 12, YG - 12, 30 * S + 24, ROWS * S + 24, ec=INK, fc="none", lw=6, r=10, z=5)
        txt(c, (X0 + xd1) / 2, YG - 60, "dev  100", fs=36, color=BLUE, fam=BF)
        txt(c, (XT + xt1) / 2, YG - 60, "test  300", fs=36, color=INK, fam=BF)
    if f >= 3:
        xm = (X0 + xd1) / 2
        arr(c, (xm, yb + 20), (xm, yb + 90), color=BLUE, lw=4, head=26)
        txt(c, X0 - 10, yb + 135, "chosen here", fs=32, ha="left", color=BLUE, fam=BF)
        for n, s in enumerate(["few-shot examples", "prompt wording", "LoRA settings"]):
            txt(c, X0 - 10, yb + 200 + n * 66, s, fs=30, ha="left")
    if f >= 4:
        xm = (XT + xt1) / 2
        arr(c, (xm, yb + 20), (xm, yb + 90), color=INK, lw=4, head=26)
        txt(c, xm, yb + 135, "scored once, at the end", fs=32, fam=BF)
        txt(c, xm, yb + 200, "never used to choose anything", fs=30, color=MUTED)
    if prog:
        progress(c, f - 1, STEPS, CW, CH, w=420, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], 2200, hold=4500)
    draw(4, prog=False).save(NAME, OUT)                # the static picture, for C9 (no progress bar)
    print("rare in dev", RARE[:100].sum(), "in test", RARE[100:].sum())
