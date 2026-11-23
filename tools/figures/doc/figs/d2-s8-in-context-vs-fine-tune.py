"""S8 D.2 "No weight changes: the examples act through attention". Fine-tuning vs in-context learning.

Left, fine-tuning: gradient steps on labelled examples change W (blue wash, the LoRA-figure grammar: frozen grey,
trained blue); every later call uses the changed W. Right, in-context learning: W stays grey and fixed; the examples
are extra tokens in the input, and the answer position's attention reaches back to them (plum lines, width ~
weight); the next call without them is back to the zero-shot answer.

Task, prompts and answer probabilities are those of d2-s7-llm-context-window (zero-shot: economy 0.41,
welfare 0.33, ...; few-shot with 3 examples: welfare 0.71, ...), shortened to fit. The attention weights from the
answer position are hand-picked and labelled illustrative (they sum to 1). W's grey shades are seeded N(0, 1)
numbers, the blue wash |N(0, 0.3)|, as in d2-s7-llm-lora.

Frames: 1 fine-tuning (left); 2 in-context, few-shot (right); 3 the next call without the examples (right).
Outputs d2-s8-in-context-vs-fine-tune-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s7_llm_common import (Canvas, INK, MUTED, BLUE, PLUM, OCHRE, GHOST, txt, rbox, arr, hbars, progress, render,
                              tint, width)

NAME = "d2-s8-in-context-vs-fine-tune"
rng = np.random.default_rng(7)
W0 = rng.normal(0, 1, (6, 6))
DW = np.abs(rng.normal(0, 0.3, (6, 6)))
LABELS = ["welfare", "economy", "social groups", "other"]
P_ZERO = [0.33, 0.41, 0.14, 0.12]
P_FEW = [0.71, 0.12, 0.11, 0.06]
ITEM = "Every pensioner will get free bus travel."
FEW = [("system", "Classify the policy domain.", 0.05), ("user", "We will cut corporation tax.", 0.06),
       ("model", "economy", 0.22), ("user", "Free nursery places for every child.", 0.09),
       ("model", "welfare", 0.31), ("user", "We will strengthen NATO.", 0.05),
       ("model", "external relations", 0.12), ("user", ITEM, 0.10)]
ZERO = [("system", "Classify the policy domain.", 0.30), ("user", ITEM, 0.70)]
assert abs(sum(w for *_, w in FEW) - 1) < 1e-9 and abs(sum(w for *_, w in ZERO) - 1) < 1e-9

CW, CH = 2900, 1400
STEPS = ["fine-tuning", "in-context: few-shot", "next call: no examples"]


def grid(c, x0, y0, S, trained, frozen=False):
    for i in range(6):
        for j in range(6):
            g = 0.93 - 0.5 * (np.tanh(W0[i, j]) + 1) / 2
            fc = (g, g, g)
            if trained:
                t = min(1, DW[i, j] / 0.6)
                b = np.array([int(BLUE[k:k + 2], 16) / 255 for k in (1, 3, 5)])
                fc = tuple((1 - 0.65 * t) * np.array(fc) + 0.65 * t * b)
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="white", lw=1.6, zorder=3))
    c.ax.add_patch(Rectangle((x0, y0), 6 * S, 6 * S, fc="none", ec=BLUE if trained else "#6a6a6a", lw=3.4,
                             zorder=4))


def lines_box(c, x0, y0, rows, w, lh=58, fs=22, dim=False):
    """Prompt lines: role muted, text plain. Returns the y of each line and the right end of each text."""
    rbox(c, x0, y0, w, lh * len(rows) + 30, ec="#9a9a9a", fc="white", lw=2.6, r=14)
    ys, ends = [], []
    for k, (role, s, *_) in enumerate(rows):
        y = y0 + 15 + lh * (k + 0.5)
        txt(c, x0 + 22, y, role + ":" if role else "", fs=fs - 2, ha="left", color=GHOST if dim else (OCHRE if role == "model"
                                                                                       else MUTED))
        txt(c, x0 + 165, y, s, fs=fs, ha="left", color=GHOST if dim else INK)
        ys.append(y)
        ends.append(x0 + 165 + width(c, s, fs))
    return ys, ends


def left(c, on=True):
    x0 = 60
    col = INK if on else GHOST
    txt(c, x0, 170, "fine-tuning: change the weights", fs=30, ha="left", color=BLUE if on else GHOST)
    txt(c, x0, 250, "training, once", fs=24, ha="left", color=MUTED if on else GHOST)
    rows = [("user", "We will cut corporation tax."), ("model", "economy"), ("user", "... a free nursery place."),
            ("model", "welfare"), ("", "... thousands more")]
    lines_box(c, x0, 290, rows, 800, lh=54, fs=21, dim=not on)
    arr(c, (x0 + 815, 450), (x0 + 980, 450), color=BLUE if on else GHOST, lw=4, head=28)
    txt(c, x0 + 897, 380, "gradient", fs=21, color=BLUE if on else GHOST)
    txt(c, x0 + 897, 412, "steps", fs=21, color=BLUE if on else GHOST)
    grid(c, x0 + 1000, 310, 46, trained=on)
    txt(c, x0 + 1000 + 138, 610, r"$W$ changed", fs=24, color=col)
    txt(c, x0, 720, "every later call", fs=24, ha="left", color=MUTED if on else GHOST)
    lines_box(c, x0, 760, [("user", ITEM)], 900, lh=60, fs=21, dim=not on)
    arr(c, (x0 + 915, 805), (x0 + 980, 805), color="#8a8a8a" if on else GHOST, lw=3.6, head=26)
    grid(c, x0 + 992, 739, 22, trained=on)
    arr(c, (x0 + 1134, 805), (x0 + 1195, 805), color="#8a8a8a" if on else GHOST, lw=3.6, head=26)
    txt(c, x0 + 1205, 805, "welfare", fs=26, ha="left", color=INK if on else GHOST)
    txt(c, x0 + 680, 950, "the change persists: it is in the weights", fs=26, color=col)


def right(c, f):
    x0 = 1500
    txt(c, x0, 170, "in-context learning: change the input", fs=30, ha="left", color=PLUM)
    rows = FEW if f == 2 else ZERO
    txt(c, x0, 250, "few-shot prompt: three worked examples" if f == 2 else "next call: the examples are gone",
        fs=24, ha="left", color=MUTED)
    lh = 54
    ys, ends = lines_box(c, x0, 290, rows, 900, lh=lh, fs=21)
    ya = 290 + lh * len(rows) + 30 + 50
    rbox(c, x0, ya - 30, 900, 60, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=2.6, r=12)
    txt(c, x0 + 22, ya, "model:", fs=19, ha="left", color=OCHRE)
    txt(c, x0 + 165, ya, "the answer is written here", fs=21, ha="left", color=MUTED)
    # attention from the answer position: one plum cell per line (S6 grammar), the weight printed
    xw = x0 + 920
    txt(c, xw + 50, 260, "attention", fs=20, color=PLUM)
    for y, (_, _, w) in zip(ys, rows):
        c.ax.add_patch(Rectangle((xw, y - lh / 2 + 3), 100, lh - 6, fc=tint(PLUM, 0.12 + 0.85 * min(1, w / 0.7)),
                                 ec="white", lw=1.5, zorder=3))
        txt(c, xw + 50, y, f"{w:.2f}", fs=20, color="white" if w >= 0.3 else INK)
    arr(c, (xw + 50, ya - 34), (xw + 50, ys[-1] + lh / 2), color=PLUM, lw=3, head=20)
    txt(c, x0, ya + 62, "attention from the answer position (illustrative)", fs=20, ha="left",
        color=PLUM)
    # frozen weights
    gx, gy = 2640, 300
    grid(c, gx, gy, 32, trained=False)
    txt(c, gx + 96, gy + 230, r"$W$ frozen", fs=24)
    txt(c, gx + 96, gy + 270, "same in every call", fs=20, color=MUTED)
    # the answer
    probs = P_FEW if f == 2 else P_ZERO
    hot = int(np.argmax(probs))
    yb = ya + 150
    hbars(c, x0 + 60, yb, LABELS, probs, L=420, rh=50, bh=34, hot=hot, fs=22, vfs=20, label_w=190)
    if f == 3:
        txt(c, x0 + 780, yb + 50, "the effect is gone:", fs=26, ha="left", color=INK)
        txt(c, x0 + 780, yb + 95, "back to economy", fs=26, ha="left", color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "fine-tuning changes the weights; in-context learning changes only the input", fs=32, ha="left")
    c.ax.plot([1450, 1450], [140, 1200], color="#dddddd", lw=2.4, zorder=0)
    left(c, on=True)
    if f >= 2:
        right(c, f)
    progress(c, f - 1, STEPS, CW, CH, w=600, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3200, 4000, 5000])
