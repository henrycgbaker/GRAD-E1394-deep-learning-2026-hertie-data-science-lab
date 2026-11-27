"""d2-s5-unit-three: dense, convolutional and recurrent unit as THREE separate figures, each in two versions
on one canvas size (replaces the composite d2-s5-rnn-unit-parallel on the slide; one idea per figure).
  -net  a network dependency diagram in the S2 neuron style: every input a node (or an image cell), each wired
        into Sigma through its own weight
  -mat  the same unit in matrix form: the input as a row vector (or an image window), times (x) / star (conv) its
        weights as a column (or kernel), one arrow into Sigma (recurrent: h_{t-1} x w_hh under x_t x w_xh, two arrows)
The slide shows the -net figures first, then swaps each for its -mat version in place: Sigma, + b, z, g, h, the
equation and the layer output on the right are drawn by the same code at the same positions in both versions.
  dense  x_1 .. x_d, own weights w (8 x 1 in -mat): g = ReLU
  conv   a 3 x 3 window through all C = 3 channels (gold, as Day 1 S4), the kernel W (C x 3 x 3) shared over
         positions: g = ReLU. -net: no image grid, the input as three stacked 7 x 7 sheets of NODES paling out at the
         edges; only the window's 27 nodes are wired into Sigma, the rest pale grey; -mat: the image as three stacked channel grids star three stacked kernel
         grids
  rec    x_t (blue, w_xh) and h_{t-1} (terracotta, w_hh) into the same Sigma: g = tanh (the RNN convention)
Colours: data grey; dense / W_xh weights blue, W_hh terracotta; kernel blue like every weight matrix (-mat);
activation red; the bias neutral dark grey in all three; no titles or sentences inside.
C3 style (c3_style.py) in the -mat figures: every vector/matrix (x, w, X, W, the output row / feature map) is a c3
block: data greyscale, weights (w, w_xh, w_hh, the kernel W) in their colour. The unit itself (Sigma, + b, g, h) is
the same drawing as in the -net figures (the slide swaps -net for -mat in place), so it keeps its node icons."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint
from c3_style import block as c3block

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


def row(c, x0, y, vals, fc=None, s=S, weight=None):
    """A row vector centred on y (c3 block; fc kept for the old call signature, unused)."""
    c3block(c, x0, y - s / 2, np.asarray(vals)[None], weight=weight, S=s)
    return x0 + len(vals) * s


def col(c, x, y, vals, fc=None, s=S, weight=None):
    """A column vector centred on y (c3 block)."""
    n = len(vals)
    c3block(c, x, y - n * s / 2, np.asarray(vals)[:, None], weight=weight, S=s)


def arrow(c, p, q, color="#808080", lw=3.4):
    c.ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=26),
                  zorder=3)


def unit(c, icon, glabel, eq, eq_dy=232):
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
    c.text((XS + XH) / 2, YC + eq_dy, eq, fs=24, color=INK)


def out_row(c, n, j, name, x0=1870):
    vals = np.random.default_rng(5).uniform(-1, 1, n)
    row(c, x0, YC, vals, lambda k, v: gcol(v))
    c.ax.add_patch(Rectangle((x0 + j * S, YC - S / 2), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x0 + n * S / 2, YC - 66, name, fs=26)
    c.text(x0 + n * S / 2, YC + 56, r"$\mathrm{one\ entry}$", fs=20, color=MUTED)


def out_map(c, x0m=1870):
    y0m = YC - 2 * S
    m = np.random.default_rng(6).uniform(-1, 1, (4, 4))
    c3block(c, x0m, y0m, m, S=S)
    c.ax.add_patch(Rectangle((x0m + S, y0m + S), S, S, fc="none", ec=INK, lw=4.5, zorder=5))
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
    """A colour input as INPUT NODES (the S2 neuron style), no image grid: three channel layers stacked, each a
    7 x 7 sheet of nodes in perspective that pales out towards its edges; the 3 x 3 window in the middle of each
    sheet is outlined in gold and its 27 nodes are wired into Sigma through their kernel weights, the other nodes
    stay pale grey and unconnected."""
    from matplotlib.patches import Polygon
    c = Canvas(CW, CH)
    n = 7                                                         # nodes per side of each sheet (H = W = 7)
    ex, ey = np.array([54.0, 0.0]), np.array([26.0, -20.0])       # along a row (right), along a column (back)
    xc0 = 470.0
    for ch, yc in enumerate((YC - 146, YC + 2, YC + 150)):        # channel 1 on top
        O = np.array([xc0, yc]) - (n / 2) * ex - (n / 2) * ey
        def P(i, j, O=O):
            return O + j * ex + i * ey
        win = [P(2, 2), P(2, 5), P(5, 5), P(5, 2)]
        c.ax.add_patch(Polygon(win, closed=True, fc=tint(OCHRE, 0.10), ec=OCHRE, lw=3.5, zorder=2 + ch * 0.1))
        c.text(P(0, 0)[0] - 30, (P(0, 0)[1] + P(n, 0)[1]) / 2, rf"$c = {ch + 1}$", fs=20, color=MUTED, ha="right")
        for i in range(n - 1, -1, -1):                            # back to front
            for j in range(n):
                p = P(i + 0.5, j + 0.5)
                d = max(abs(i - 3), abs(j - 3))                   # rings out from the window centre
                if d <= 1:
                    c.line(tuple(p), (XS, YC), 0, RS + 4, color=BLUE, lw=1.6, z=3)
                    c.ax.add_patch(Circle(tuple(p), 11, fc="white", ec=INK, lw=2.4, zorder=6 + ch + 0.01 * (n - i)))
                else:
                    al = {2: 0.55, 3: 0.22}[d]
                    c.ax.add_patch(Circle(tuple(p), 11, fc="white", ec="#9a9a9a", lw=1.8, alpha=al,
                                          zorder=5 + ch + 0.01 * (n - i)))
    c.text(xc0 - 150, 30, r"$\mathbf{X}$", fs=28)
    c.text(xc0, CH - 22, r"$C \times H \times W$", fs=20, color=MUTED)
    c.text(910, 52, r"$\times\,W_{cpq}$", fs=26, color=BLUE)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \sum_{c,p,q} X_{cpq} W_{cpq} + b, \qquad h = g(z)$", eq_dy=232)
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
    col(c, xe + 100, YC, w, weight=BLUE)
    c.text(xe + 100 + S / 2, YC - 4 * S - 40, r"$\mathbf{w}$", fs=28, color=BLUE)
    into_sigma(c, xe + 100 + S + 20)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \mathbf{x}\,\mathbf{w} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}$")
    return c


def conv_mat():
    """The same unit in matrix form: the image as three stacked channel grids (C x H x W, back to front), the
    window outlined in gold on each, star the kernel as three stacked 3 x 3 grids (C x 3 x 3), one arrow into
    Sigma."""
    c = Canvas(CW, CH)
    rng = np.random.default_rng(13)
    ox, oy = 22, -22                                  # offset of each channel behind the one in front
    x0, y0 = 420, YC - 2.5 * S + 22
    img = np.random.default_rng(3).uniform(0, 1, (3, 5, 5))
    for ch in (2, 1, 0):                              # back to front
        xb, yb = x0 + ch * ox, y0 + ch * oy
        c3block(c, xb, yb, img[ch], S=S, prob=True, z=2 + 3 * (2 - ch))
        c.ax.add_patch(Rectangle((xb + S, yb + S), 3 * S, 3 * S, fc="none", ec=OCHRE, lw=4, zorder=4.5 + 3 * (2 - ch)))
    c.text(x0 + 2.5 * S + ox, y0 + 2 * oy - 40, r"$\mathbf{X}$", fs=28)
    c.text(x0 + 2.5 * S, y0 + 5 * S + 34, r"$C \times H \times W$", fs=20, color=MUTED)
    xk = x0 + 5 * S + 2 * ox + 110
    c.text(xk - 60, YC, r"$\star$", fs=34, color=DARK)
    K = rng.uniform(-1, 1, (3, 3, 3))
    yk = YC - 1.5 * S + 22
    for ch in (2, 1, 0):
        xb, yb = xk + ch * ox, yk + ch * oy
        c3block(c, xb, yb, K[ch], weight=BLUE, S=S, scale=np.abs(K).max(), z=2 + 3 * (2 - ch))
    c.text(xk + 1.5 * S + ox, yk + 2 * oy - 40, r"$\mathbf{W}$", fs=28)
    c.text(xk + 1.5 * S, yk + 3 * S + 34, r"$C \times 3 \times 3$", fs=20, color=MUTED)
    into_sigma(c, xk + 3 * S + 2 * ox + 20)
    unit(c, "relu", r"$g = \mathrm{ReLU}$", r"$z = \sum_{c,p,q} X_{cpq} W_{cpq} + b, \qquad h = g(z)$", eq_dy=232)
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
    xe = row(c, x0, yx, rng.uniform(-1, 1, 8), s=s)
    row(c, x0, yh, rng.uniform(-1, 1, 6), s=s)
    c.text(x0 - 30, yx, r"$\mathbf{x}_t$", fs=28, ha="right")
    c.text(x0 - 30, yh, r"$\mathbf{h}_{t-1}$", fs=28, ha="right")
    xc = xe + 95
    for y, n, colr, lab in ((yx, 8, BLUE, r"$\mathbf{w}_{xh}$"), (yh, 6, TERRA, r"$\mathbf{w}_{hh}$")):
        c.text(xe + 47, y, r"$\times$", fs=28, color=DARK)
        col(c, xc, y, rng.uniform(-1, 1, n), s=s, weight=colr)
        c.text(xc + s + 16, y - n * s / 2 + 18, lab, fs=26, color=colr, ha="left")
        c.arrow((xc + s + 16, y), (XS, YC), 0, RS + 4, lw=3.4, head=26)
    unit(c, "tanh", r"$g = \tanh$", r"$z = \mathbf{x}_t\mathbf{w}_{xh} + \mathbf{h}_{t-1}\mathbf{w}_{hh} + b, \qquad h = g(z)$")
    out_row(c, 6, 2, r"$\mathbf{h}_t$")
    return c


if __name__ == "__main__":
    for tag, net, mat in (("dense", dense_net, dense_mat), ("conv", conv_net, conv_mat), ("rec", rec_net, rec_mat)):
        net().save(f"{NAME}-{tag}-net", OUT)
        mat().save(f"{NAME}-{tag}-mat", OUT)
