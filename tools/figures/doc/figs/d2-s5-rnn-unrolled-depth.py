"""d2-s5-rnn-unrolled-depth: the unrolled RNN read as a deep network.
Top: a Day-1-style MLP, x (3) -> h1 (4) -> h2 (4) -> y (2), with three different weight matrices W1, W2, W3
(blue, teal, plum as in S1; line width = |w|, random but fixed, so every fan looks different).
Bottom: the RNN chain h_0 -> h_1 -> ... -> h_5, laid out the same way: each step is one more layer, each x_t comes in
from the side (blue), and every layer-to-layer fan is the same W_hh (terracotta, the W_hh of d2-s5-rnn-step-matmul,
so every fan has the identical pattern of line widths).
Frames -1..-2: T = 5 | ... continued to h_100: a 100-layer network whose every layer shares one W_hh."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TEAL, PLUM, TERRA, MUTED, INK, tint

W_HH = np.array([[0.5, -0.3, 0.4, 0.2],
                 [0.3, 0.6, -0.2, -0.5],
                 [-0.4, 0.2, 0.7, 0.3],
                 [0.2, -0.4, 0.3, 0.6]])
rng = np.random.default_rng(7)
W1, W2, W3 = (np.round(rng.uniform(-0.9, 0.9, s), 1) for s in ((3, 4), (4, 4), (4, 2)))

CW, CH = 2600, 1520
SP, R = 84, 30
YM, YR = 370, 1010                      # centres of the MLP and the RNN rows
X0, DX = 300, 370


def ys(n, yc):
    return [yc + (i - (n - 1) / 2) * SP for i in range(n)]


def fan(c, xa, na, xb, nb, yc, W, color, ra=R, rb=R):
    for i, y1 in enumerate(ys(na, yc)):
        for j, y2 in enumerate(ys(nb, yc)):
            p, q = np.array([xa, y1]), np.array([xb, y2])
            d = (q - p) / np.linalg.norm(q - p)
            a, b = p + d * (ra + 2), q - d * (rb + 2)
            c.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.0 + 3.6 * abs(W[i, j]), alpha=0.9, zorder=1,
                      solid_capstyle="round")


def column(c, x, n, yc, icon=None, fc="white"):
    for y in ys(n, yc):
        c.node((x, y), R, icon=icon, icon_color=ACT, lw=3.8, fc=fc)


def draw(k):
    c = Canvas(CW, CH)
    # ---- MLP
    xs = [X0 + i * DX for i in range(4)]
    for (xa, na, xb, nb, W, col, lab) in ((xs[0], 3, xs[1], 4, W1, BLUE, r"$\mathbf{W}_1$"),
                                          (xs[1], 4, xs[2], 4, W2, TEAL, r"$\mathbf{W}_2$"),
                                          (xs[2], 4, xs[3], 2, W3, PLUM, r"$\mathbf{W}_3$")):
        fan(c, xa, na, xb, nb, YM, W, col)
        c.text((xa + xb) / 2, YM - 2 * SP - 30, lab, fs=32, color=col)
    column(c, xs[0], 3, YM, fc="#e6e6e6")
    column(c, xs[1], 4, YM, icon="sigmoid")
    column(c, xs[2], 4, YM, icon="sigmoid")
    column(c, xs[3], 2, YM)
    for x, s in zip(xs, (r"$\mathbf{x}$", r"$\mathbf{h}_1$", r"$\mathbf{h}_2$", r"$\hat{\mathbf{y}}$")):
        c.text(x, YM + 2 * SP + 30, s, fs=30)
    c.text(60, 70, r"$\mathrm{MLP\ (Day\ 1):\ 3\ layers,\ 3\ different\ weight\ matrices}$", fs=32, ha="left")
    # ---- RNN unrolled
    T = 5
    rx = [X0 - 110 + t * DX for t in range(T + 1)]
    for t in range(1, T + 1):
        fan(c, rx[t - 1], 4, rx[t], 4, YR, W_HH, TERRA)
        c.text((rx[t - 1] + rx[t]) / 2, YR - 2 * SP - 30, r"$\mathbf{W}_{hh}$", fs=30, color=TERRA)
        xb = (rx[t], YR + 2 * SP + 150)
        c.node(xb, 32, fc="#e6e6e6", lw=3.4)
        c.arrow(xb, (rx[t], YR + 1.5 * SP), 32, R + 4, color=BLUE, lw=4.0, head=24)
        c.text(rx[t] + 46, xb[1], rf"$\mathbf{{x}}_{{{t}}}$", fs=28, ha="left")
    for t in range(T + 1):
        column(c, rx[t], 4, YR, icon="tanh" if t else None)
        c.text(rx[t] - 52, YR + 2 * SP + 14, rf"$\mathbf{{h}}_{{{t}}}$", fs=28, ha="right")
    c.text(60, 680, r"$\mathrm{RNN\ unrolled:\ one\ layer\ per\ token,\ the\ same\ }\mathbf{W}_{hh}\mathrm{\ every\ time}$",
           fs=32, ha="left")
    if k == 2:
        xd, xe = rx[T] + 200, rx[T] + 330
        for y in ys(4, YR):
            c.ax.plot([rx[T] + R + 4, xd - 50], [y, y], color=tint(TERRA, 0.6), lw=2.2, ls=(0, (4, 3)), zorder=1)
        c.dots(xd, YR, fs=34, color=INK)
        column(c, xe, 4, YR, icon="tanh")
        c.text(xe - 52, YR + 2 * SP + 14, r"$\mathbf{h}_{100}$", fs=28, ha="right")
        c.text(CW / 2, CH - 60, r"$\mathrm{a\ 100}$-$\mathrm{token\ sentence\ =\ a\ 100}$-$\mathrm{layer\ network\ whose"
                                r"\ every\ layer\ shares\ one\ }\mathbf{W}_{hh}$", fs=32, color=INK)
    else:
        c.text(CW / 2, CH - 60, r"$T = 5\ \mathrm{tokens\ =\ 5\ layers\ deep}$", fs=32, color=INK)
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
    draw(2).save("d2-s5-rnn-unrolled-depth", OUT)
    frames = [snap(draw(k), f"d2-s5-rnn-unrolled-depth-{k}") for k in (1, 2)]
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/d2-s5-rnn-unrolled-depth.gif", save_all=True, append_images=q[1:], duration=[2800, 4200],
              loop=0, optimize=True)
