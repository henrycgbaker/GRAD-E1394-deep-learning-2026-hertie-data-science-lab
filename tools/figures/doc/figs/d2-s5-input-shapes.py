"""d2-s5-input-shapes: what one observation is, and what a batch of N of them is, for the three models on the
'Language modelling as multi-class classification' slide. Rows: tabular (regression / classification),
image (CNN), text (language model). Columns: one observation | a batch of N. One click per frame:
  -1  the 'one observation' column: x (1 x d), X (C x H x W), X (T x d)
  -2  + the 'batch' column: (N, d), (N, C, H, W), (N, T, d), with the first observation in each batch outlined
      in ochre, the same as the 'one observation' heading: a batch just adds N in front
d2-s5-input-shapes.gif plays them; d2-s5-input-shapes.png = frame 2. Labels: name on top, dims below, symbolic only.
Colours: data grey; the one observation inside each batch ochre (a selection)."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, W, snap, write_gif

NAME = "d2-s5-input-shapes"
S = 34
CW, CH = 2050, 1330
X_LAB, X_OBS, X_BAT = 420, 620, 1180          # row labels right edge; left edges of the two columns
ROWS = [240, 600, 980]                          # top of each row's drawing
rng = np.random.default_rng(7)


def grid(c, x, y, rows, cols, z=3, ec=INK, lw=2.4):
    c.ax.add_patch(Rectangle((x, y), cols * S, rows * S, fc="white", ec="none", zorder=z - .2))
    for i in range(rows):
        for j in range(cols):
            g = 0.88 - 0.55 * abs(rng.uniform(-1, 1))
            c.ax.add_patch(Rectangle((x + j * S, y + i * S), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.0, zorder=z))
    c.ax.add_patch(Rectangle((x, y), cols * S, rows * S, fc="none", ec=ec, lw=lw, zorder=z + .5))


def box(c, x, y, w, h, z):
    c.ax.add_patch(Rectangle((x - 6, y - 6), w + 12, h + 12, fc="none", ec=OCHRE, lw=4.5, zorder=z))


def labels(c, cx, top, bottom, name, dims, ncol=INK):
    c.text(cx, top - 40, name, fs=26, color=ncol)
    c.text(cx, bottom + 34, dims, fs=20, color=MUTED)


def image(c, x, y, z, hi=False):
    """C = 3 channels of an H x W = 4 x 4 grid, back to front; returns its bounding box."""
    ox, oy = 30, -24
    for ch in reversed(range(3)):
        grid(c, x + ch * ox, y + ch * oy, 4, 4, z=z + (2 - ch) * .3)
    if hi:
        box(c, x, y + 2 * oy, 4 * S + 2 * ox, 4 * S - 2 * oy, z + 2)
    return x, y + 2 * oy, x + 4 * S + 2 * ox, y + 4 * S


def draw(k):
    c = Canvas(CW, CH)
    c.text(X_OBS + 130, 70, W("one observation"), fs=28, color=OCHRE if k >= 2 else INK)
    if k >= 2:
        c.text(X_BAT + 200, 70, W("a batch of " ) + r"$N$", fs=28, color=INK)
    names = [W("tabular"), W("image"), W("text")]
    subs = [W("regression, classification"), W("CNN"), W("language model")]
    for r, y in enumerate(ROWS):
        c.text(X_LAB, y + 60, names[r], fs=26, ha="right", color=INK)
        c.text(X_LAB, y + 100, subs[r], fs=19, ha="right", color=MUTED)

    # tabular: x is one row, 1 x d; the batch is N rows, N x d
    y = ROWS[0] + 40
    grid(c, X_OBS, y, 1, 6)
    labels(c, X_OBS + 3 * S, y, y + S, r"$\mathbf{x}$", r"$1 \times d$")
    if k >= 2:
        yb = ROWS[0] - 10
        grid(c, X_BAT, yb, 4, 6)
        box(c, X_BAT, yb, 6 * S, S, 6)
        labels(c, X_BAT + 3 * S, yb, yb + 4 * S, r"$\mathbf{X}$", r"$N \times d$")

    # image: C x H x W; the batch stacks N images, N x C x H x W
    y = ROWS[1] + 30
    x0, t0, x1, b0 = image(c, X_OBS, y, 3)
    labels(c, (x0 + x1) / 2, t0, b0, r"$\mathbf{X}$", r"$C \times H \times W$")
    if k >= 2:
        bx, by, gap = X_BAT, y, 230
        for n in range(3):
            image(c, bx + n * gap, by, 3, hi=(n == 0))
        c.text(bx + 3 * gap - 10, by + 2 * S - 24, r"$\cdots$", fs=30, ha="left", color=MUTED)
        labels(c, bx + gap + (4 * S + 60) / 2, t0, b0, r"$\mathbf{X}$", r"$N \times C \times H \times W$")

    # text: X is T x d (one row per token); the batch stacks N sequences, N x T x d
    y = ROWS[2]
    grid(c, X_OBS, y, 5, 6)
    labels(c, X_OBS + 3 * S, y, y + 5 * S, r"$\mathbf{X}$", r"$T \times d$")
    if k >= 2:
        bx, by, ox, oy = X_BAT, ROWS[2] + 40, 60, -30
        for n in reversed(range(3)):
            grid(c, bx + n * ox, by + n * oy, 5, 6, z=3 + (2 - n) * 2)
        box(c, bx, by, 6 * S, 5 * S, 9)
        labels(c, bx + (6 * S + 2 * ox) / 2, by + 2 * oy, by + 5 * S, r"$\mathbf{X}$", r"$N \times T \times d$")
    return c


if __name__ == "__main__":
    frames = []
    for k in (1, 2):
        rng = np.random.default_rng(7)
        frames.append(snap(draw(k), f"{NAME}-{k}"))
    rng = np.random.default_rng(7)
    draw(2).save(NAME, OUT)
    write_gif(frames, [2600, 5000], f"{NAME}.gif")
