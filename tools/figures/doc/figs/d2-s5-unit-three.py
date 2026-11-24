"""d2-s5-unit-three: dense, convolutional and recurrent unit as THREE separate figures on one canvas size
(replaces the composite d2-s5-rnn-unit-parallel on the slide; one idea per figure).
Each: the input as a row vector (or an image window), times (x) / star (conv) its weights as a column (or kernel),
one arrow into Sigma (+ b from below), z, the activation g, h; the equation UNDER the unit; on the right the
layer's output with this unit's value highlighted (same grey for all three: dense h (1 x H), conv feature map,
recurrent h_t (1 x d_h)).
  -dense  x (1 x 8) x w (8 x 1): g = ReLU (the usual choice)
  -conv   a 3 x 3 window of the image star the kernel W (3 x 3): g = ReLU
  -rec    x_t (1 x 8) x w_xh  +  h_{t-1} (1 x 6) x w_hh: g = tanh (the RNN convention)
Colours: data grey; dense / W_xh weights blue, W_hh terracotta; kernel on the diverging blue-white-red scale;
activation red; no titles or sentences inside."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, MUTED, INK, tint

NAME = "d2-s5-unit-three"
CW, CH = 2350, 470
YC = 215
S = 40
rng = np.random.default_rng(12)
DIV = LinearSegmentedColormap.from_list("div", ["#3b6ea8", "#ffffff", "#b3302f"])
XS, XG, XH = 1200, 1440, 1660                 # Sigma, g, h nodes
DARK = "#555555"


def gcol(v, base=0.86, k=0.55):
    g = max(0.25, base - k * min(1, abs(v)))
    return (g, g, g)


def row(c, x0, y, vals, fc, s=S):
    for j, v in enumerate(vals):
        c.ax.add_patch(Rectangle((x0 + j * s, y - s / 2), s, s, fc=fc(j, v), ec="#8a8a8a", lw=1.3, zorder=2))
    return x0 + len(vals) * s


def col(c, x, y, vals, fc, s=S):
    n = len(vals)
    for i, v in enumerate(vals):
        c.ax.add_patch(Rectangle((x, y - n * s / 2 + i * s), s, s, fc=fc(i, v), ec="#8a8a8a", lw=1.3, zorder=2))


def arrow(c, p, q, color="#808080", lw=3.4):
    c.ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=26),
                  zorder=3)


def unit(c, icon, glabel, eq, xin):
    """xin: x where the input arrow into Sigma starts."""
    arrow(c, (xin, YC), (XS - 64, YC))
    c.node((XS, YC), r=60, label=r"$\Sigma$", fs=30, lw=4)
    arrow(c, (XS, YC + 130), (XS, YC + 64), color=DARK)
    c.ax.add_patch(plt_circle((XS, YC + 130)))
    c.text(XS + 26, YC + 132, r"$+\,b$", fs=24, color=DARK, ha="left")
    arrow(c, (XS + 64, YC), (XG - 52, YC))
    c.text((XS + XG) / 2, YC - 34, r"$z$", fs=24)
    c.node((XG, YC), r=48, icon=icon, icon_color=ACT, lw=3.5)
    c.text(XG, YC + 80, glabel, fs=22, color=ACT)
    arrow(c, (XG + 52, YC), (XH - 52, YC))
    c.node((XH, YC), r=48, label=r"$h$", fs=28, lw=3.5)
    c.text((XS + XH) / 2, YC + 205, eq, fs=24, color=INK)


def plt_circle(p):
    from matplotlib.patches import Circle
    return Circle(p, 9, fc=DARK, ec="none", zorder=4)


def out_row(c, n, j, name, x0=1870):
    vals = rng.uniform(-1, 1, n)
    row(c, x0, YC, vals, lambda k, v: gcol(v))
    c.ax.add_patch(Rectangle((x0 + j * S * 1.4, YC - S * 0.7), S * 1.4, S * 1.4, fc="none", ec=INK, lw=4, zorder=5)) \
        if False else c.ax.add_patch(Rectangle((x0 + j * S, YC - S / 2), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.ax.plot([XH + 50, x0 + (j + .5) * S], [YC, YC - S / 2 - 4], color=DARK, lw=2, ls=(0, (3, 3)), zorder=1)
    c.text(x0 + n * S / 2, YC - 60, name, fs=26)
    c.text(x0 + n * S / 2, YC + 56, r"$\mathrm{one\ entry}$", fs=20, color=MUTED)


def dense():
    c = Canvas(CW, CH)
    x = rng.uniform(-1, 1, 8)
    w = rng.uniform(-1, 1, 8)
    xe = row(c, 330, YC, x, lambda j, v: gcol(v))
    c.text(330 + 4 * S, YC - 50, r"$\mathbf{x}$", fs=28)
    c.text(xe + 50, YC, r"$\times$", fs=30, color=DARK)
    col(c, xe + 100, YC, w, lambda i, v: tint(BLUE, 0.25 + 0.4 * abs(v)))
    c.text(xe + 100 + S / 2, YC - 4 * S - 40, r"$\mathbf{w}$", fs=28, color=BLUE)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \mathbf{x}\,\mathbf{w} + b, \qquad h = g(z)$", xe + 100 + S + 20)
    out_row(c, 6, 2, r"$\mathbf{h}$")
    return c


def conv():
    c = Canvas(CW, CH)
    img = rng.uniform(0, 1, (5, 5))
    x0, y0 = 450, YC - 2.5 * S
    for i in range(5):
        for j in range(5):
            gv = 0.92 - 0.6 * img[i, j]
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=(gv, gv, gv), ec="#8a8a8a", lw=1.2, zorder=2))
    c.ax.add_patch(Rectangle((x0 + S, y0 + S), 3 * S, 3 * S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x0 + 2.5 * S, y0 - 40, r"$\mathbf{X}$", fs=28)
    c.text(x0 + 2.5 * S, y0 + 5 * S + 36, r"$\mathrm{one\ window}$", fs=20, color=MUTED)
    xk = x0 + 5 * S + 110
    c.text(xk - 55, YC, r"$\star$", fs=34, color=DARK)
    K = rng.uniform(-1, 1, (3, 3))
    for i in range(3):
        for j in range(3):
            c.ax.add_patch(Rectangle((xk + j * S, YC - 1.5 * S + i * S), S, S, fc=DIV((K[i, j] + 1) / 2),
                                     ec="#8a8a8a", lw=1.2, zorder=2))
    c.text(xk + 1.5 * S, YC - 1.5 * S - 40, r"$\mathbf{W}$", fs=28)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \sum_{p,q} X_{pq} W_{pq} + b, \qquad h = g(z)$", xk + 3 * S + 20)
    x0m, y0m = 1870, YC - 2 * S
    m = rng.uniform(-1, 1, (4, 4))
    for i in range(4):
        for j in range(4):
            c.ax.add_patch(Rectangle((x0m + j * S, y0m + i * S), S, S, fc=gcol(m[i, j]), ec="#8a8a8a", lw=1.2,
                                     zorder=2))
    c.ax.add_patch(Rectangle((x0m, y0m), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.ax.plot([XH + 50, x0m + S / 2], [YC, y0m - 4], color=DARK, lw=2, ls=(0, (3, 3)), zorder=1)
    c.text(x0m + 2 * S, y0m - 50, r"$\mathrm{feature\ map}$", fs=24)
    c.text(x0m + 2 * S, y0m + 4 * S + 36, r"$\mathrm{one\ cell}$", fs=20, color=MUTED)
    return c


def rec():
    c = Canvas(CW, CH)
    x = rng.uniform(-1, 1, 8)
    h = rng.uniform(-1, 1, 6)
    x0 = 130
    xe = row(c, x0, YC, x, lambda j, v: gcol(v))
    c.text(x0 + 4 * S, YC - 50, r"$\mathbf{x}_t$", fs=28)
    c.text(xe + 34, YC, r"$\times$", fs=28, color=DARK)
    col(c, xe + 68, YC, rng.uniform(-1, 1, 8), lambda i, v: tint(BLUE, 0.25 + 0.4 * abs(v)))
    c.text(xe + 68 + S / 2, YC - 4 * S - 34, r"$\mathbf{w}_{xh}$", fs=26, color=BLUE)
    xp = xe + 68 + S + 50
    c.text(xp, YC, r"$+$", fs=36, color=DARK)
    xe2 = row(c, xp + 50, YC, h, lambda j, v: gcol(v, 0.78))
    c.text(xp + 50 + 3 * S, YC - 50, r"$\mathbf{h}_{t-1}$", fs=28)
    c.text(xe2 + 34, YC, r"$\times$", fs=28, color=DARK)
    col(c, xe2 + 68, YC, rng.uniform(-1, 1, 6), lambda i, v: tint(TERRA, 0.25 + 0.4 * abs(v)))
    c.text(xe2 + 68 + S / 2, YC - 3 * S - 34, r"$\mathbf{w}_{hh}$", fs=26, color=TERRA)
    unit(c, "tanh", r"$g = \tanh$", r"$z = \mathbf{x}_t\mathbf{w}_{xh} + \mathbf{h}_{t-1}\mathbf{w}_{hh} + b, \qquad h = g(z)$",
         xe2 + 68 + S + 16)
    out_row(c, 6, 2, r"$\mathbf{h}_t$")
    return c


if __name__ == "__main__":
    for tag, fn in (("dense", dense), ("conv", conv), ("rec", rec)):
        fn().save(f"{NAME}-{tag}", OUT)
