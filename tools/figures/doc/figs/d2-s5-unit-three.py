"""d2-s5-unit-three: dense, convolutional and recurrent unit as THREE separate figures, each in two versions
on one canvas size (replaces the composite d2-s5-rnn-unit-parallel on the slide; one idea per figure).
  -net  a network dependency diagram in the S2 neuron style: every input a node (or an image cell), each wired
        into Sigma through its own weight
  -mat  the same unit in matrix form: the input as a row vector (or an image window), times (x) / star (conv) its
        weights as a column (or kernel), one arrow into Sigma (recurrent: h_{t-1} x w_hh under x_t x w_xh, two arrows)
The slide shows the -net figures first, then swaps each for its -mat version in place: Sigma, + b, z, g, h, the
equation and the layer output on the right are drawn by the same code at the same positions in both versions.
  dense  x_1 .. x_d, own weights w (8 x 1 in -mat): g = ReLU
  conv   a 3 x 3 window of the image (gold, as Day 1 S4), the kernel W shared over positions: g = ReLU
  rec    x_t (blue, w_xh) and h_{t-1} (terracotta, w_hh) into the same Sigma: g = tanh (the RNN convention)
Colours: data grey; dense / W_xh weights blue, W_hh terracotta; kernel on the diverging blue-white-red scale (-mat);
activation red; the bias neutral dark grey in all three; no titles or sentences inside."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint

NAME = "d2-s5-unit-three"
CW, CH = 2350, 560
YC = 277
S = 40
DIV = LinearSegmentedColormap.from_list("div", ["#3b6ea8", "#ffffff", "#b3302f"])
XS, XG, XH = 1200, 1440, 1660                 # Sigma, g, h nodes (same in every figure)
RS = 64                                       # Sigma radius
DARK = "#555555"
XIN = 300                                     # x of the input nodes (-net)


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


def unit(c, icon, glabel, eq):
    """Sigma, + b, z, g, h and the equation: identical in every figure and both versions."""
    c.node((XS, YC), r=RS, label=r"$\Sigma$", fs=30, lw=4)
    arrow(c, (XS, YC + 130), (XS, YC + RS + 4), color=DARK)
    c.ax.add_patch(Circle((XS, YC + 130), 9, fc=DARK, ec="none", zorder=4))
    c.text(XS + 26, YC + 132, r"$+\,b$", fs=24, color=DARK, ha="left")
    arrow(c, (XS + RS + 4, YC), (XG - 52, YC))
    c.text((XS + XG) / 2, YC - 34, r"$z$", fs=24)
    c.node((XG, YC), r=48, icon=icon, icon_color=ACT, lw=3.5)
    c.text(XG, YC + 80, glabel, fs=22, color=ACT)
    arrow(c, (XG + 52, YC), (XH - 52, YC))
    c.node((XH, YC), r=48, label=r"$h$", fs=28, lw=3.5)
    c.text((XS + XH) / 2, YC + 205, eq, fs=24, color=INK)


def out_row(c, n, j, name, x0=1870):
    vals = np.random.default_rng(5).uniform(-1, 1, n)
    row(c, x0, YC, vals, lambda k, v: gcol(v))
    c.ax.add_patch(Rectangle((x0 + j * S, YC - S / 2), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x0 + n * S / 2, YC - 60, name, fs=26)
    c.text(x0 + n * S / 2, YC + 56, r"$\mathrm{one\ entry}$", fs=20, color=MUTED)


def out_map(c, x0m=1870):
    y0m = YC - 2 * S
    m = np.random.default_rng(6).uniform(-1, 1, (4, 4))
    for i in range(4):
        for j in range(4):
            c.ax.add_patch(Rectangle((x0m + j * S, y0m + i * S), S, S, fc=gcol(m[i, j]), ec="#8a8a8a", lw=1.2,
                                     zorder=2))
    c.ax.add_patch(Rectangle((x0m, y0m), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x0m + 2 * S, y0m - 50, r"$\mathrm{feature\ map}$", fs=24)
    c.text(x0m + 2 * S, y0m + 4 * S + 36, r"$\mathrm{one\ cell}$", fs=20, color=MUTED)


def image(c, x0, y0, P):
    """5 x 5 image with the centre 3 x 3 window outlined in gold (as Day 1 S4); returns the window cell centres."""
    img = np.random.default_rng(3).uniform(0, 1, (5, 5))
    for i in range(5):
        for j in range(5):
            gv = 0.92 - 0.6 * img[i, j]
            c.ax.add_patch(Rectangle((x0 + j * P, y0 + i * P), P, P, fc=(gv, gv, gv), ec="#8a8a8a", lw=1.2, zorder=2))
    c.ax.add_patch(Rectangle((x0 + P, y0 + P), 3 * P, 3 * P, fc="none", ec=OCHRE, lw=5.5, zorder=5))
    c.text(x0 + 2.5 * P, y0 - 40, r"$\mathbf{X}$", fs=28)
    c.text(x0 + 2.5 * P, y0 + 5 * P + 36, r"$\mathrm{one\ window}$", fs=20, color=MUTED)
    return [(x0 + 4 * P, y0 + (i + 1.5) * P + (j - 1) * 11) for i in range(3) for j in range(3)]


# ---------- network versions ----------

def edge(c, p, color, r=46):
    c.arrow(p, (XS, YC), r, RS, color=color, lw=3.4, head=24)


def along(p, t):
    return p[0] + t * (XS - p[0]), p[1] + t * (YC - p[1])


def dense_net():
    c = Canvas(CW, CH)
    ps = [(XIN, YC - 180), (XIN, YC), (XIN, YC + 180)]
    for p in ps:
        edge(c, p, BLUE, r=50)
    for p, lab in zip(ps, (r"$x_1$", r"$x_j$", r"$x_d$")):
        c.node(p, r=50, label=lab, fs=28, lw=4)
    for y in (YC - 90, YC + 90):
        c.text(XIN, y, r"$\vdots$", fs=24, color=DARK)
    c.text(XIN - 110, YC, r"$\mathbf{x}$", fs=30)
    for p, lab, dy in zip(ps, (r"$\times\,w_1$", r"$\times\,w_j$", r"$\times\,w_d$"), (-36, -30, 40)):
        x, y = along(p, 0.42)
        c.text(x, y + dy, lab, fs=26, color=BLUE)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \mathbf{x}\,\mathbf{w} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}$")
    return c


def conv_net():
    c = Canvas(CW, CH)
    P = 56
    cells = image(c, 200, YC - 2.5 * P, P)
    for p in cells:                                   # one wire per window cell, leaving the window's right edge
        c.line(p, (XS, YC), 0, RS + 4, color=BLUE, lw=2.0, z=4)
    c.text(830, YC - 92, r"$\times\,W_{pq}$", fs=26, color=BLUE)
    c.text(830, YC + 100, r"$\mathrm{shared\ over\ positions}$", fs=20, color=MUTED)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \sum_{p,q} X_{pq} W_{pq} + b, \qquad h = g(z)$")
    out_map(c)
    return c


def rec_net():
    c = Canvas(CW, CH)
    R = 42
    xs = [(XIN, YC - 220), (XIN, YC - 70)]
    hs = [(XIN, YC + 70), (XIN, YC + 220)]
    for p in xs:
        edge(c, p, BLUE, r=R)
    for p in hs:
        edge(c, p, TERRA, r=R)
    for p, lab in zip(xs + hs, (r"$x_1$", r"$x_d$", r"$h_1$", r"$h_{d_h}$")):
        c.node(p, r=R, label=lab, fs=23, lw=4)
    for y in (YC - 145, YC + 145):
        c.text(XIN, y, r"$\vdots$", fs=22, color=DARK)
    c.text(XIN - 110, YC - 145, r"$\mathbf{x}_t$", fs=30)
    c.text(XIN - 110, YC + 145, r"$\mathbf{h}_{t-1}$", fs=30)
    x, y = along(xs[0], 0.42)
    c.text(x, y - 40, r"$\times\,\mathbf{w}_{xh}$", fs=26, color=BLUE)
    x, y = along(hs[1], 0.42)
    c.text(x, y + 44, r"$\times\,\mathbf{w}_{hh}$", fs=26, color=TERRA)
    unit(c, "tanh", r"$g = \tanh$", r"$z = \mathbf{x}_t\mathbf{w}_{xh} + \mathbf{h}_{t-1}\mathbf{w}_{hh} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}_t$")
    return c


# ---------- matrix-vector versions ----------

def into_sigma(c, xin):
    arrow(c, (xin, YC), (XS - RS - 4, YC))


def dense_mat():
    c = Canvas(CW, CH)
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, 8)
    w = rng.uniform(-1, 1, 8)
    xe = row(c, 330, YC, x, lambda j, v: gcol(v))
    c.text(330 + 4 * S, YC - 50, r"$\mathbf{x}$", fs=28)
    c.text(xe + 50, YC, r"$\times$", fs=30, color=DARK)
    col(c, xe + 100, YC, w, lambda i, v: tint(BLUE, 0.25 + 0.4 * abs(v)))
    c.text(xe + 100 + S / 2, YC - 4 * S - 40, r"$\mathbf{w}$", fs=28, color=BLUE)
    into_sigma(c, xe + 100 + S + 20)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \mathbf{x}\,\mathbf{w} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}$")
    return c


def conv_mat():
    c = Canvas(CW, CH)
    rng = np.random.default_rng(13)
    x0 = 450
    image(c, x0, YC - 2.5 * S, S)
    xk = x0 + 5 * S + 110
    c.text(xk - 55, YC, r"$\star$", fs=34, color=DARK)
    K = rng.uniform(-1, 1, (3, 3))
    for i in range(3):
        for j in range(3):
            c.ax.add_patch(Rectangle((xk + j * S, YC - 1.5 * S + i * S), S, S, fc=DIV((K[i, j] + 1) / 2),
                                     ec="#8a8a8a", lw=1.2, zorder=2))
    c.text(xk + 1.5 * S, YC - 1.5 * S - 40, r"$\mathbf{W}$", fs=28)
    into_sigma(c, xk + 3 * S + 20)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \sum_{p,q} X_{pq} W_{pq} + b, \qquad h = g(z)$")
    out_map(c)
    return c


def rec_mat():
    """x_t x w_xh above, h_{t-1} x w_hh below it (same left edges and x positions), both arrows into Sigma."""
    c = Canvas(CW, CH)
    rng = np.random.default_rng(14)
    s, gap = 32, 36
    top = YC - (14 * s + gap) / 2
    yx, yh = top + 4 * s, top + 8 * s + gap + 3 * s          # centres of the w_xh and w_hh columns
    x0 = 330
    xe = row(c, x0, yx, rng.uniform(-1, 1, 8), lambda j, v: gcol(v), s=s)
    row(c, x0, yh, rng.uniform(-1, 1, 6), lambda j, v: gcol(v, 0.78), s=s)
    c.text(x0 - 30, yx, r"$\mathbf{x}_t$", fs=28, ha="right")
    c.text(x0 - 30, yh, r"$\mathbf{h}_{t-1}$", fs=28, ha="right")
    xc = xe + 70
    for y, n, colr, lab in ((yx, 8, BLUE, r"$\mathbf{w}_{xh}$"), (yh, 6, TERRA, r"$\mathbf{w}_{hh}$")):
        c.text(xe + 35, y, r"$\times$", fs=28, color=DARK)
        col(c, xc, y, rng.uniform(-1, 1, n), lambda i, v, colr=colr: tint(colr, 0.25 + 0.4 * abs(v)), s=s)
        c.text(xc + s + 16, y - n * s / 2 + 18, lab, fs=26, color=colr, ha="left")
        c.arrow((xc + s + 16, y), (XS, YC), 0, RS + 4, lw=3.4, head=26)
    unit(c, "tanh", r"$g = \tanh$", r"$z = \mathbf{x}_t\mathbf{w}_{xh} + \mathbf{h}_{t-1}\mathbf{w}_{hh} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}_t$")
    return c


if __name__ == "__main__":
    for tag, net, mat in (("dense", dense_net, dense_mat), ("conv", conv_net, conv_mat), ("rec", rec_net, rec_mat)):
        net().save(f"{NAME}-{tag}-net", OUT)
        mat().save(f"{NAME}-{tag}-mat", OUT)
