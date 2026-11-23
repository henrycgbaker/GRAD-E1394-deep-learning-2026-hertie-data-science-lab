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


def lines_box(c, x0, y0, rows, w, lh=58, fs=22, dim=False, tx=175):
    """Prompt lines: role muted, text plain. Returns the y of each line and the right end of each text."""
    rbox(c, x0, y0, w, lh * len(rows) + 30, ec="#9a9a9a", fc="white", lw=2.6, r=14)
    ys, ends = [], []
    for k, (role, s, *_) in enumerate(rows):
        y = y0 + 15 + lh * (k + 0.5)
        txt(c, x0 + 22, y, role + ":" if role else "", fs=fs - 2, ha="left", color=GHOST if dim else (OCHRE if role == "model"
                                                                                       else MUTED))
        txt(c, x0 + tx, y, s, fs=fs, ha="left", color=GHOST if dim else INK)
        ys.append(y)
        ends.append(x0 + tx + width(c, s, fs))
    assert max(ends) < x0 + w - 15, f"text runs past its box: {max(ends) - x0 - w:.0f}"
    return ys, ends


XL, XD, XR = 50, 1350, 1400       # left column, divider, right column
FS = 24                           # prompt text


def left(c, on=True):
    x0 = XL
    col = INK if on else GHOST
    txt(c, x0, 160, "fine-tuning: change the weights", fs=32, ha="left", color=BLUE if on else GHOST)
    txt(c, x0, 245, "training, once", fs=26, ha="left", color=MUTED if on else GHOST)
    rows = [("user", "We will cut corporation tax."), ("model", "economy"), ("user", "... a free nursery place."),
            ("model", "welfare"), ("", "... thousands more")]
    lines_box(c, x0, 290, rows, 820, lh=60, fs=FS, dim=not on)
    arr(c, (x0 + 838, 455), (x0 + 992, 455), color=BLUE if on else GHOST, lw=4, head=28)
    txt(c, x0 + 915, 388, "gradient", fs=21, color=BLUE if on else GHOST)
    txt(c, x0 + 915, 420, "steps", fs=21, color=BLUE if on else GHOST)
    grid(c, x0 + 1010, 323, 44, trained=on)
    txt(c, x0 + 1010 + 132, 645, r"$W$ changed", fs=26, color=col)
    # every later call: the item goes in, through the changed W, and the answer comes out
    txt(c, x0, 745, "every later call", fs=26, ha="left", color=MUTED if on else GHOST)
    lines_box(c, x0, 785, [("user", ITEM)], 1080, lh=64, fs=FS, dim=not on)
    yb = 785 + 94                                         # bottom of the box
    gx, gy, gs = x0 + 520, yb + 60, 22
    arr(c, (gx + 3 * gs, yb + 4), (gx + 3 * gs, gy - 6), color="#8a8a8a" if on else GHOST, lw=3.6, head=26)
    grid(c, gx, gy, gs, trained=on)
    arr(c, (gx + 6 * gs + 12, gy + 3 * gs), (gx + 6 * gs + 80, gy + 3 * gs), color="#8a8a8a" if on else GHOST,
        lw=3.6, head=26)
    txt(c, gx + 6 * gs + 95, gy + 3 * gs, "welfare", fs=28, ha="left", color=INK if on else GHOST)
    txt(c, x0 + 640, 1175, "the change persists: it is in the weights", fs=28, color=col)


def right(c, f):
    x0, bw = XR, 1100
    txt(c, x0, 160, "in-context learning: change the input", fs=32, ha="left", color=PLUM)
    rows = FEW if f == 2 else ZERO
    txt(c, x0, 245, "few-shot prompt: three worked examples" if f == 2 else "next call: the examples are gone",
        fs=26, ha="left", color=MUTED)
    lh = 62
    ys, ends = lines_box(c, x0, 290, rows, bw, lh=lh, fs=FS, tx=195)
    ya = 290 + lh * len(rows) + 30 + 52
    rbox(c, x0, ya - 32, bw, 64, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=2.6, r=12)
    txt(c, x0 + 22, ya, "model:", fs=FS - 2, ha="left", color=OCHRE)
    txt(c, x0 + 195, ya, "the answer is written here", fs=FS, ha="left", color=MUTED)
    # attention from the answer position: one plum cell per line (S6 grammar), the weight printed
    xw = x0 + bw + 15
    txt(c, xw + 55, 250, "attention", fs=22, color=PLUM)
    for y, (_, _, w) in zip(ys, rows):
        c.ax.add_patch(Rectangle((xw, y - lh / 2 + 3), 110, lh - 6, fc=tint(PLUM, 0.12 + 0.85 * min(1, w / 0.7)),
                                 ec="white", lw=1.5, zorder=3))
        txt(c, xw + 55, y, f"{w:.2f}", fs=22, color="white" if w >= 0.3 else INK)
    arr(c, (xw + 55, ya - 36), (xw + 55, ys[-1] + lh / 2), color=PLUM, lw=3, head=20)
    txt(c, x0, ya + 66, "attention from the answer position (illustrative)", fs=22, ha="left", color=PLUM)
    # frozen weights: same place in both frames
    gx, gy, gs = 2685, 330, 30
    grid(c, gx, gy, gs, trained=False)
    txt(c, gx + 3 * gs, gy + 230, r"$W$ frozen", fs=25)
    txt(c, gx + 3 * gs, gy + 280, "same in", fs=22, color=MUTED)
    txt(c, gx + 3 * gs, gy + 320, "every call", fs=22, color=MUTED)
    # the answer
    probs = P_FEW if f == 2 else P_ZERO
    hot = int(np.argmax(probs))
    yb = ya + 158
    hbars(c, x0 + 60, yb, LABELS, probs, L=460, rh=54, bh=36, hot=hot, fs=24, vfs=22, label_w=210)
    if f == 3:
        txt(c, x0 + 680, yb + 54, "the effect is gone:", fs=28, ha="left", color=INK)
        txt(c, x0 + 680, yb + 104, "back to economy", fs=28, ha="left", color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, XL, 62, "fine-tuning changes the weights; in-context learning changes only the input", fs=34, ha="left")
    c.ax.plot([XD, XD], [125, 1225], color="#dddddd", lw=2.4, zorder=0)
    left(c, on=True)
    if f >= 2:
        right(c, f)
    progress(c, f - 1, STEPS, CW, CH, w=600, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3200, 4000, 5000])
