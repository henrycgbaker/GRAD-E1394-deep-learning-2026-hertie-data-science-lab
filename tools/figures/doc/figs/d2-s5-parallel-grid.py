"""S5 Limit #3 (Henry, 2026-11-26): what is sequential, and when. A 2 x 2 grid: rows encoder (reads a given text) /
decoder (writes text), columns training (every true word known) / generation (writing new text); each cell split into
recurrence | attention. In each half five greyscale token cells with the compute step that produces each one written
underneath: 1 2 3 4 5 joined by arrows = sequential, 1 1 1 1 1 = parallel.
   1  the empty grid
   2  recurrence: sequential in all four cells
   3  attention: parallel everywhere except decoder x generation (red box): attention fixes training, not generation
Writes d2-s5-parallel-grid-1..3.png, .gif, .png (= frame 3)."""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle, FancyArrowPatch
from d2_common import Canvas, OUT, INK, MUTED, ACT, TEAL, tint

NAME = "d2-s5-parallel-grid"
W_, H_ = 2860, 1330
X0, Y0 = 600, 300            # grid top-left
CW, CH = 1060, 470           # cell size
GREYS = [0.55, 0.35, 0.7, 0.45, 0.6]
SQ = 60
SEQ, PAR = "#4a4a4a", TEAL


def grey(v):
    g = int(255 - 150 * v)
    return "#%02x%02x%02x" % (g, g, g)


def half(c, cx, cy, kind, title):
    c.text(cx, cy - 150, title, fs=24, color=MUTED)
    xs = [cx - 2 * (SQ + 30) + k * (SQ + 30) for k in range(5)]
    for k, x in enumerate(xs):
        c.ax.add_patch(Rectangle((x - SQ / 2, cy - SQ / 2), SQ, SQ, fc=grey(GREYS[k]), ec="#555555", lw=2.2, zorder=3))
        step = k + 1 if kind == "seq" else 1
        c.text(x, cy + SQ / 2 + 34, rf"${step}$", fs=24, color=SEQ if kind == "seq" else PAR)
        if kind == "seq" and k < 4:
            c.ax.add_patch(FancyArrowPatch((x + SQ / 2 + 2, cy), (xs[k + 1] - SQ / 2 - 2, cy), arrowstyle="-|>",
                                           mutation_scale=18, lw=2.4, color=SEQ, zorder=4, shrinkA=0, shrinkB=0))
    word = "sequential" if kind == "seq" else "parallel"
    c.text(cx, cy + SQ / 2 + 100, word, fs=26, color=SEQ if kind == "seq" else PAR)


def frame(n):
    c = Canvas(W_, H_)
    for i, lab in enumerate(["training", "generation"]):
        c.text(X0 + CW * (i + 0.5), Y0 - 150, lab, fs=34, color=INK)
    c.text(X0 + CW * 0.5, Y0 - 55, "every true word known", fs=22, color=MUTED)
    c.text(X0 + CW * 1.5, Y0 - 55, "writing new text", fs=22, color=MUTED)
    for j, (lab, sub) in enumerate([("encoder", "reads a given text"), ("decoder", "writes text")]):
        c.text(X0 - 40, Y0 + CH * (j + 0.5) - 30, lab, fs=34, color=INK, ha="right")
        c.text(X0 - 40, Y0 + CH * (j + 0.5) + 40, sub, fs=22, color=MUTED, ha="right")
    for i in range(2):
        for j in range(2):
            x, y = X0 + CW * i, Y0 + CH * j
            c.ax.add_patch(Rectangle((x, y), CW, CH, fc="none", ec="#bbbbbb", lw=2.4, zorder=1))
            c.ax.plot([x + CW / 2] * 2, [y + 40, y + CH - 40], color="#dddddd", lw=2, ls=(0, (4, 4)), zorder=1)
            cy = y + CH / 2 + 10
            if n >= 2:
                half(c, x + CW / 4, cy, "seq", "recurrence")
            if n >= 3:
                half(c, x + 3 * CW / 4, cy, "seq" if (i, j) == (1, 1) else "par", "attention")
    if n >= 3:
        x, y = X0 + CW * 1.5, Y0 + CH
        c.ax.add_patch(Rectangle((x + 12, y + 14), CW / 2 - 24, CH - 28, fc="none", ec=ACT, lw=4, zorder=5))
    return c


def png(c, path=None):
    buf = io.BytesIO()
    c.fig.savefig(path or buf, dpi=110, facecolor="white", format="png")
    plt.close(c.fig)
    if path is None:
        buf.seek(0)
        return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    ims = []
    for n in (1, 2, 3):
        c = frame(n)
        c.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=110, facecolor="white")
        ims.append(Image.open(f"{OUT}/{NAME}-{n}.png").convert("RGB"))
        plt.close(c.fig)
    c = frame(3)
    c.save(NAME, OUT, png_dpi=110)
    ims[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=ims[1:], duration=[1500, 2200, 3500], loop=0)
