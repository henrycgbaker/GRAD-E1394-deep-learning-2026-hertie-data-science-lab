"""S8 D.1 / D.2 "Zero-shot, few-shot": the prompt is input the model conditions on; no weight changes.

Main: two calls to ONE model. The model box and its weight grid are drawn identically in both rows (frozen: grey,
a lock bar) and joined by "=": only the context differs, the instruction and the item alone (zero-shot) or with
three worked examples in front (few-shot), and the answer moves. Frame 1: zero-shot; frame 2: + few-shot.
Alt: the few-shot context as one row of chunks; plum arcs from the answer position back to every chunk, line width
~ attention weight: the examples act through attention, most of it on the example labels.

Task, labels and answer probabilities are those of d2-s7-llm-context-window (zero-shot economy 0.41, welfare 0.33;
few-shot welfare 0.71). The attention weights are hand-picked, sum to 1, labelled illustrative, and are the same as
in d2-s8-in-context-vs-fine-tune. Chunk widths follow their text, not token counts.
Outputs d2-s8-in-context-1..2.png, .gif, .png/.svg (= frame 2); d2-s8-in-context-alt.png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_s7_llm_common import (Canvas, OUT, INK, MUTED, PLUM, OCHRE, SAGE, GHOST, txt, rbox, arr, hbars, model_box,
                              render, tint, width)

NAME = "d2-s8-in-context"
rng = np.random.default_rng(7)
W0 = rng.normal(0, 1, (5, 5))
LABELS = ["welfare", "economy", "social groups", "other"]
P_ZERO = [0.33, 0.41, 0.14, 0.12]
P_FEW = [0.71, 0.12, 0.11, 0.06]
# (text, kind, attention weight from the answer position)
FEW = [("instruction", "ins", 0.05), ("ex. 1", "ex", 0.06), ("economy", "lab", 0.22), ("ex. 2", "ex", 0.09),
       ("welfare", "lab", 0.31), ("ex. 3", "ex", 0.05), ("external relations", "lab", 0.12), ("item", "item", 0.10)]
ZERO = [("instruction", "ins", 0), ("item", "item", 0)]
STYLE = {"ins": ("#8a8a8a", "white"), "ex": (SAGE, tint(SAGE, 0.12)), "lab": (OCHRE, tint(OCHRE, 0.18)),
         "item": (INK, "white")}
CW, CH = 2800, 1250
X0 = 60
MX0, MW, MH = 1720, 300, 200
FS = 22


def chunks(c, y, rows, dim=False):
    """Draw the context as a row of chunks; returns the centre x of each chunk and the right end."""
    x, xs = X0, []
    for s, kind, _ in rows:
        w = width(c, s, FS) + 36
        ec, fc = STYLE[kind]
        rbox(c, x, y - 32, w, 64, ec=GHOST if dim else ec, fc=fc, lw=3.0, r=12)
        txt(c, x + w / 2, y, s, fs=FS, color=GHOST if dim else INK)
        xs.append(x + w / 2)
        x += w + 10
    return xs, x


def frozen_model(c, y):
    model_box(c, MX0, y - MH / 2, MW, MH, label="", fs=30)
    txt(c, MX0 + MW / 2, y - 52, "model", fs=28, z=9)
    S = 18
    gx, gy = MX0 + MW / 2 - 2.5 * S, y + 30
    for i in range(5):
        for j in range(5):
            g = 0.9 - 0.5 * (np.tanh(W0[i, j]) + 1) / 2
            c.ax.add_patch(Rectangle((gx + j * S, gy + i * S - 2 * S), S, S, fc=(g, g, g), ec="white", lw=1.2,
                                     zorder=8))
    c.ax.add_patch(Rectangle((gx, gy - 2 * S), 5 * S, 5 * S, fc="none", ec="#6a6a6a", lw=2.4, zorder=9))


def row(c, y, rows, probs, label):
    txt(c, X0, y - 75, label, fs=24, ha="left", color=MUTED)
    xs, xe = chunks(c, y, rows)
    arr(c, (xe + 6, y), (MX0 - 14, y), color="#8a8a8a", lw=3.6, head=26)
    frozen_model(c, y)
    arr(c, (MX0 + MW + 12, y), (MX0 + MW + 80, y), color="#8a8a8a", lw=3.6, head=26)
    hbars(c, MX0 + MW + 170, y - 75, LABELS, probs, L=330, rh=50, bh=34, hot=int(np.argmax(probs)), fs=22, vfs=20,
          label_w=180)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "same model, same weights: only the context differs", fs=32, ha="left")
    y1, y2 = 330, 830
    row(c, y1, ZERO, P_ZERO, "zero-shot: the instruction and the item")
    if f >= 2:
        row(c, y2, FEW, P_FEW, "few-shot: three worked examples in front")
        xm = MX0 + MW / 2
        txt(c, xm, (y1 + y2) / 2 - 20, "=", fs=60, color=INK)
        txt(c, xm, (y1 + y2) / 2 + 45, "the same weights, unchanged", fs=22, color=MUTED)
        txt(c, CW / 2, 1150, "the answer moved from economy to welfare; no weight changed", fs=26)
    return c


def draw_alt():
    c = Canvas(CW, 820)
    c.fig.canvas.draw()
    txt(c, 60, 70, "the examples act through attention: where the answer position looks", fs=32, ha="left")
    y = 560
    xs, xe = chunks(c, y, FEW)
    # the answer position
    xa = xe + 80
    rbox(c, xe + 10, y - 32, 140, 64, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=3.4, r=12)
    txt(c, xe + 80, y, "answer", fs=FS, color=OCHRE)
    for x, (s, kind, w) in zip(xs, FEW):
        c.ax.add_patch(FancyArrowPatch((xa, y - 44), (x, y - 36), connectionstyle="arc3,rad=0.32", arrowstyle="-|>",
                                       mutation_scale=16 + 30 * w, lw=1.2 + 28 * w,
                                       color=tint(PLUM, 0.35 + 0.65 * w / 0.31), zorder=2))
        txt(c, x, y + 62, f"{w:.2f}", fs=22, color=PLUM)
    txt(c, X0, y + 62, "", fs=22)
    txt(c, X0, y + 120, "attention weight from the answer position (illustrative; they sum to 1): most of it goes "
        "to the example labels (economy, welfare, ...)", fs=22, ha="left", color=MUTED)
    arr(c, (xe + 160, y), (xe + 280, y), color="#8a8a8a", lw=3.4, head=24)
    hbars(c, xe + 330, y - 75, LABELS, P_FEW, L=300, rh=50, bh=34, hot=0, fs=22, vfs=20, label_w=170)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2], [3500, 5000])
    draw_alt().save(NAME + "-alt", OUT)
