"""d2-s5-rnn-unit-parallel: the recurrent unit next to the two units students already know, in one visual grammar
(the look of s1-neuron-v5 and s4-fc-vs-conv-unit: inputs -> weights -> Sigma, + b from below, z -> g -> h).
  (a) dense unit (Day 1 S1): all of x, its own weights w
  (b) convolutional unit (Day 1 S4): one 3x3 window of the image, the kernel W, shared across positions -> one cell
      of the feature map
  (c) recurrent unit at step t: x_t AND the previous state h_{t-1}; column j of W_xh (blue) and of W_hh (terracotta),
      shared across time steps -> entry j of h_t
Only the wiring into Sigma changes; the bias and the squash are the same in all three.
Frames -1..-4: (a) | + (b) | + (c) | all three, with the shared part (Sigma, b, g) banded and labelled.
Colours: data grey, weights coloured (dense/conv/W_xh blue, W_hh terracotta), the window gold (as S4), g red."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint

CW, CH = 2520, 1930
XG, HG = "#d6d6d6", "#bdbdbd"
DARK = "#555555"
SX, GX, HX = 1390, 1770, 2100          # Sigma, g, h node centres (same in every row)
R = 62
XW = 860                               # left edge of the weight cells
ROWS = {"a": 400, "b": 930, "c": 1530}  # vertical centre of each row (clear gaps between rows)
TITLE = {k: v - (205 if k != "c" else 270) for k, v in ROWS.items()}


def cellrect(c, x, y, w, h, fc, ec="#8a8a8a", lw=1.5, z=2):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def wire(c, p, q, color, lw=2.4, alpha=0.85):
    c.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=1, alpha=alpha, solid_capstyle="round")


def tail(c, y, g_icon, g_lab, out_lab, bcol=BLUE):
    """Sigma, + b from below, z, g, h: identical in every row (bcol: the bias colour; neutral grey in the
    recurrent row, where blue would tie b to the x_t term only)."""
    c.node((SX, y), 78, label=r"$\Sigma$", fs=44)
    b0 = (SX, y + 165)
    c.arrow(b0, (SX, y), 0, 78, color=bcol, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=bcol, zorder=3)
    c.text(SX + 26, b0[1] + 4, r"$+\,b$", fs=28, color=bcol, ha="left")
    c.arrow((SX, y), (GX, y), 78, R, lw=3.6, head=26)
    c.text((SX + GX) / 2, y - 42, r"$z$", fs=32)
    c.node((GX, y), R, icon=g_icon, icon_color=ACT)
    c.text(GX, y + 98, g_lab, fs=28, color=ACT)
    c.arrow((GX, y), (HX, y), R, R, lw=3.6, head=26)
    c.node((HX, y), R, label=r"$h$", fs=40)
    c.text(HX, y + 98, out_lab, fs=24, color=MUTED)


def row_dense(c):
    y = ROWS["a"]
    S, n = 54, 5
    x0, y0 = 250, y - n * S / 2
    for i in range(n):
        cellrect(c, x0, y0 + i * S, S, S, XG)
        cellrect(c, XW, y0 + i * S, S, S, tint(BLUE, 0.45))
        wire(c, (x0 + S, y0 + (i + 0.5) * S), (XW, y0 + (i + 0.5) * S), BLUE)
        wire(c, (XW + S, y0 + (i + 0.5) * S), (SX - 78, y + (i - 2) * 16), BLUE)
    c.text(x0 - 26, y, r"$\mathbf{x}$", fs=34, ha="right")
    c.text(x0 + S / 2, y0 + n * S + 40, r"$\mathrm{all\ of\ }\mathbf{x}$", fs=24, color=DARK)
    c.text(XW + S / 2, y0 - 36, r"$\mathbf{w}$", fs=32, color=BLUE)
    c.text(XW + S / 2, y0 + n * S + 40, r"$\mathrm{own\ weights}$", fs=24, color=DARK)
    tail(c, y, "sigmoid", r"$g$", r"$\mathrm{one\ unit}$")
    c.text(90, TITLE["a"], r"$\mathrm{(a)\ dense\ unit}$", fs=32, ha="left")
    c.text(SX + 110, TITLE["a"], r"$z = \mathbf{x}\,\mathbf{w} + b,\quad h = g(z)$", fs=28, ha="left")


def row_conv(c):
    y = ROWS["b"]
    P, n = 46, 5
    x0, y0 = 150, y - n * P / 2
    img = np.zeros((n, n))
    img[:, 1] = 1
    for i in range(n):
        for j in range(n):
            inwin = i < 3 and j < 3
            v = img[i, j]
            fc = ("#ffffff" if v else "#222222") if inwin else tint("#ffffff" if v else "#222222", 0.18)
            cellrect(c, x0 + j * P, y0 + i * P, P, P, fc, ec="#9aa3ad" if inwin else "#cccccc", lw=1.2)
    c.ax.add_patch(Rectangle((x0, y0), 3 * P, 3 * P, fc="none", ec=OCHRE, lw=6, zorder=5))
    K = 50
    ky0 = y - 1.5 * K
    for i in range(3):
        for j in range(3):
            cellrect(c, XW - 40 + j * K, ky0 + i * K, K, K, tint(BLUE, 0.45))
            wire(c, (x0 + 3 * P, y0 + (i + 0.5) * P + (j - 1) * 8), (XW - 40 + (j + 0.5) * K, ky0 + (i + 0.5) * K), BLUE,
                 lw=2.0)
            wire(c, (XW - 40 + (j + 0.5) * K, ky0 + (i + 0.5) * K), (SX - 78, y + (i - 1) * 18 + (j - 1) * 6),
                 BLUE, lw=2.0)
    c.text(x0 - 26, y, r"$X$", fs=34, ha="right")
    c.text(x0 + n * P / 2, y0 + n * P + 40, r"$\mathrm{one\ window}$", fs=24, color=DARK)
    c.text(XW - 40 + 1.5 * K, ky0 - 36, r"$W$", fs=32, color=BLUE)
    c.text(XW - 40 + 1.5 * K, ky0 + 3 * K + 40, r"$\mathrm{shared\ over\ positions}$", fs=24, color=DARK)
    tail(c, y, "relu", r"$g = \mathrm{ReLU}$", r"$\mathrm{one\ map\ cell}$")
    # the feature map with this unit's cell
    m = 38
    mx, my = HX + 150, y - 1.5 * m
    for i in range(3):
        for j in range(3):
            cellrect(c, mx + j * m, my + i * m, m, m, tint("#8f739b", 0.18), ec="#bbbbbb", lw=1.2)
    c.ax.add_patch(Rectangle((mx, my), m, m, fc="none", ec=OCHRE, lw=5, zorder=5))
    c.text(90, TITLE["b"], r"$\mathrm{(b)\ convolutional\ unit}$", fs=32, ha="left")
    c.text(SX + 110, TITLE["b"], r"$z = \sum_{p,q} X_{pq}\,W_{pq} + b,\quad h = g(z)$", fs=28, ha="left")


def row_rnn(c):
    y = ROWS["c"]
    S, gap = 46, 60
    top = y - (7 * S + gap) / 2
    yx0, yh0 = top, top + 3 * S + gap
    x0 = 230
    for i in range(3):
        cellrect(c, x0 + S, yx0 + i * S, S, S, XG)
        cellrect(c, XW, yx0 + i * S, S, S, tint(BLUE, 0.45))
        wire(c, (x0 + 2 * S, yx0 + (i + 0.5) * S), (XW, yx0 + (i + 0.5) * S), BLUE)
        wire(c, (XW + S, yx0 + (i + 0.5) * S), (SX - 78, y - 40 + i * 12), BLUE)
    for i in range(4):
        cellrect(c, x0 + S, yh0 + i * S, S, S, HG)
        cellrect(c, XW, yh0 + i * S, S, S, tint(TERRA, 0.5))
        wire(c, (x0 + 2 * S, yh0 + (i + 0.5) * S), (XW, yh0 + (i + 0.5) * S), TERRA)
        wire(c, (XW + S, yh0 + (i + 0.5) * S), (SX - 78, y + 4 + i * 12), TERRA)
    c.text(x0 + S - 26, yx0 + 1.5 * S, r"$\mathbf{x}_t$", fs=34, ha="right")
    c.text(x0 + S - 26, yh0 + 2 * S, r"$\mathbf{h}_{t-1}$", fs=34, ha="right")
    c.text(x0 + 1.5 * S, yh0 + 4 * S + 40, r"$\mathrm{new\ token\ +\ old\ state}$", fs=24, color=DARK)
    c.text(XW + S / 2, yx0 - 36, r"$\mathbf{w}_{xh}$", fs=30, color=BLUE)
    c.text(XW + S / 2, yh0 + 4 * S + 38, r"$\mathbf{w}_{hh}$", fs=30, color=TERRA)
    c.text(XW + S / 2, yh0 + 4 * S + 100, r"$\mathrm{shared\ over\ time}$", fs=24, color=DARK)
    tail(c, y, "tanh", r"$g = \tanh$", r"$\mathrm{one\ entry}$", bcol=MUTED)
    m = 40
    mx, my = HX + 150, y - 2 * m
    for i in range(4):
        cellrect(c, mx, my + i * m, m, m, HG if i == 0 else tint(HG, 0.45), ec="#bbbbbb", lw=1.2)
    c.ax.add_patch(Rectangle((mx, my), m, m, fc="none", ec=INK, lw=4, zorder=5))
    c.text(mx + m + 16, y, r"$\mathbf{h}_t$", fs=28, ha="left")
    c.text(90, TITLE["c"], r"$\mathrm{(c)\ recurrent\ unit,\ step\ }t$", fs=32, ha="left")
    c.text(SX + 110, TITLE["c"], r"$z = \mathbf{x}_t\,\mathbf{w}_{xh} + \mathbf{h}_{t-1}\,\mathbf{w}_{hh} + b,\quad"
                                 r" h = g(z)$", fs=28, ha="left")


def band(c, x0, x1, y0, y1, label, fc):
    c.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=26",
                                  fc=fc, ec="none", zorder=0))
    c.text((x0 + x1) / 2, y0 + 44, label, fs=28, color=INK)


def draw(k):
    """k = 1, 2, 3: rows up to a/b/c (the earlier ones dimmed); k = 4: all three with the bands."""
    c = Canvas(CW, CH)
    rows = [row_dense, row_conv, row_rnn][:min(k, 3)]
    for f in rows:
        f(c)
    if k <= 3:                                         # dim the rows already discussed
        tops = [TITLE["a"] - 50, TITLE["b"] - 50, TITLE["c"] - 50, CH]
        for i in range(k - 1):
            c.ax.add_patch(Rectangle((0, tops[i]), CW, tops[i + 1] - tops[i] - 6, fc="white", ec="none", alpha=0.6,
                                     zorder=20))
    else:
        band(c, 50, 1160, 10, CH - 20, r"$\mathrm{differs:\ the\ inputs,\ how\ weights\ are\ shared}$",
             "#f4f4f4")
        band(c, 1200, CW - 40, 10, CH - 20, r"$\mathrm{the\ same\ in\ all\ three:\ \Sigma,\ +\,}b\mathrm{,\ then\ }g$",
             tint(ACT, 0.07))
    return c


def snap(c, stem=None):
    if stem:
        c.fig.savefig(f"{OUT}/{stem}.png", dpi=250, facecolor="white")
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=90, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    draw(4).save("d2-s5-rnn-unit-parallel", OUT)
    frames = [snap(draw(k), f"d2-s5-rnn-unit-parallel-{k}") for k in (1, 2, 3, 4)]
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/d2-s5-rnn-unit-parallel.gif", save_all=True, append_images=q[1:],
              duration=[2200, 2200, 2600, 4200], loop=0, optimize=True)
