"""v2 (Henry, 2026-11-26): in the final frame the W_hh fan leaving h_5 heads out toward the next layer and fades to
white within half a layer; after the dots, half a layer of the same fan comes back into colour as it arrives at
h_100 (with x_100 feeding in). Also split in two figures with no titles or captions inside (those are slide text):
d2-s5-mlp-depth-v2.png (the MLP) and d2-s5-rnn-unrolled-depth-v2{,-1,-2}.png/.gif (the RNN, frames T = 5 | to h_100 | on, further out, to h_1000).

d2-s5-rnn-unrolled-depth: the unrolled RNN read as a deep network.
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

CW, CH = 3400, 1520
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


def halffan(c, xa, xe, stop, fade, n=24):
    """The W_hh fan from a column at xa to one at xe, drawn only on the part of each line between the columns
    that lies left of `stop` (fade="out": leaving xa, full colour -> white) or right of it (fade="in": white ->
    full colour, arriving at xe). Same widths as the full fans."""
    for i, y1 in enumerate(ys(4, YR)):
        for j, y2 in enumerate(ys(4, YR)):
            p, q = np.array([xa, y1]), np.array([xe, y2])
            d = (q - p) / np.linalg.norm(q - p)
            a, b = p + d * (R + 2), q - d * (R + 2)
            u0 = (stop - a[0]) / (b[0] - a[0])
            lo, hi = (0.0, u0) if fade == "out" else (u0, 1.0)
            us = np.linspace(lo, hi, n + 1)
            for m in range(n):
                f = (m + 0.5) / n                      # 0 at the start of the drawn part, 1 at its end
                strength = 1 - f if fade == "out" else f
                s0, s1 = a + (b - a) * us[m], a + (b - a) * us[m + 1]
                c.ax.plot([s0[0], s1[0]], [s0[1], s1[1]], color=tint(TERRA, max(strength, 0.0) ** 1.3),
                          lw=1.0 + 3.6 * abs(W_HH[i, j]), alpha=0.9, zorder=1, solid_capstyle="butt")



def jump(c, x0, END):
    """From the layer at x0: the W_hh fan fades out within half a layer, dots, half a layer of it comes back into
    colour arriving at h_END (with x_END feeding in). Returns h_END's x."""
    HALF = DX * 0.55
    xd = x0 + HALF + 75
    xe = xd + 75 + HALF
    halffan(c, x0, xe=x0 + DX, stop=x0 + HALF, fade="out")
    halffan(c, xe - DX, xe=xe, stop=xe - HALF, fade="in")
    c.dots(xd, YR, fs=34, color=INK)
    column(c, xe, 4, YR, icon="tanh")
    c.text(xe - 52, YR + 2 * SP + 14, rf"$\mathbf{{h}}_{{{END}}}$", fs=28, ha="right")
    xb = (xe, YR + 2 * SP + 150)
    c.node(xb, 32, fc="#e6e6e6", lw=3.4)
    c.arrow(xb, (xe, YR + 1.5 * SP), 32, R + 4, color=BLUE, lw=4.0, head=24)
    c.text(xe + 46, xb[1], rf"$\mathbf{{x}}_{{{END}}}$", fs=28, ha="left")
    return xe


def column(c, x, n, yc, icon=None, fc="white"):
    for y in ys(n, yc):
        c.node((x, y), R, icon=icon, icon_color=ACT, lw=3.8, fc=fc)


YM, YR = 330, 300                       # v2: each figure on its own canvas


def draw_mlp():
    c = Canvas(1500, 660)
    xs = [X0 - 100 + i * DX for i in range(4)]
    for (xa, na, xb, nb, W, col, lab) in ((xs[0], 3, xs[1], 4, W1, BLUE, r"$\mathbf{W}_1$"),
                                          (xs[1], 4, xs[2], 4, W2, TEAL, r"$\mathbf{W}_2$"),
                                          (xs[2], 4, xs[3], 2, W3, PLUM, r"$\mathbf{W}_3$")):
        fan(c, xa, na, xb, nb, YM, W, col)
        c.text((xa + xb) / 2, YM - 2 * SP - 30, lab, fs=32, color=col)
    column(c, xs[0], 3, YM, fc="#e6e6e6")
    column(c, xs[1], 4, YM, icon="sigmoid")
    column(c, xs[2], 4, YM, icon="sigmoid")
    column(c, xs[3], 2, YM)
    for x, s_ in zip(xs, (r"$\mathbf{x}$", r"$\mathbf{h}_1$", r"$\mathbf{h}_2$", r"$\hat{\mathbf{y}}$")):
        c.text(x, YM + 2 * SP + 30, s_, fs=30)
    return c


def draw(k):
    c = Canvas(CW, 780)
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
    if k >= 2:                              # frame 2: on to h_100; frame 3: on again to h_1000, further out
        x0 = rx[T]
        for END in ((100,) if k == 2 else (100, 1000)):
            x0 = jump(c, x0, END)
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
    draw_mlp().save("d2-s5-mlp-depth-v2", OUT)
    draw(3).save("d2-s5-rnn-unrolled-depth-v2", OUT)
    frames = [snap(draw(k), f"d2-s5-rnn-unrolled-depth-v2-{k}") for k in (1, 2, 3)]
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/d2-s5-rnn-unrolled-depth-v2.gif", save_all=True, append_images=q[1:], duration=[2800, 3200, 4500],
              loop=0, optimize=True)
