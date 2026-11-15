"""
Two-hidden-layer MLP diagram (inputs x, hidden h(1), h(2), outputs; weights W, biases b).

Editable source for the figure in S1 (companion notes, week 2 style).
Run:  python gen_mlp_two_hidden.py [outdir]
Writes: s1-mlp-two-hidden.svg  and  s1-mlp-two-hidden.png

Everything is parameterised at the top: layer heights, node positions, colours,
line widths, labels. Edit and re-run.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from nn_style import center_ink

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

# ---------- style ----------
EDGE = "#111111"      # node outline
ARROW = "#808080"     # connections
ICON = "#7a7a7a"      # sigmoid curve
DOT = "#9a9a9a"       # dotted axes inside the nodes
LW_NODE = 5.0
LW_ARROW = 3.4
R = 70                # node radius (hidden / output / input)
R_BIAS = 46           # bias node radius
GAP = 6               # gap between arrow tip and node outline
HEAD = 26             # arrow head size

# ---------- layout (figure units; y grows downward) ----------
W, H = 1130, 1170
Y_IN, Y_H1, Y_H2, Y_OUT = 1070, 715, 430, 105
X_H = [270, 565, 860]
X_IN = X_H            # same x as the hidden layers: vertical arrows
X_OUT = [430, 720]
X_BIAS = 995
Y_BIAS = {1: 1010, 2: 690, 3: 370}   # bias node feeding layer 1, 2, 3

fig = plt.figure(figsize=(W / 150, H / 150), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.set_aspect("equal")
ax.axis("off")


def arrow(p, q, rp, rq):
    """Arrow from node at p (radius rp) to node at q (radius rq), clipped to the outlines."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    a = p + d * (rp + GAP * 0.4)
    b = q - d * (rq + GAP)
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=HEAD, lw=LW_ARROW,
        color=ARROW, shrinkA=0, shrinkB=0, zorder=1, joinstyle="miter"))


def node(c, r=R, sigmoid=False, label=None, label_size=34):
    ax.add_patch(Circle(c, r, fc="white", ec=EDGE, lw=LW_NODE, zorder=3))
    if sigmoid:
        x0, y0 = c
        L = r * 0.82
        ax.plot([x0 - L, x0 + L], [y0, y0], ls=(0, (1, 3)), lw=2.0, color=DOT, zorder=4)
        ax.plot([x0, x0], [y0 - L, y0 + L], ls=(0, (1, 3)), lw=2.0, color=DOT, zorder=4)
        Lc = 0.74 * r                       # the curve stays inside the node
        t = np.linspace(-Lc, Lc, 120)
        ax.plot(x0 + t, y0 - 0.46 * Lc * np.tanh(t / (0.45 * Lc)),
                color=ICON, lw=3.6, zorder=5, solid_capstyle="round")
    if label:
        t = ax.text(*c, label, ha="center", va="center", fontsize=label_size, zorder=6)
        center_ink(fig, ax, t, *c)


def dots(x, y):
    ax.text(x, y, r"$\cdots$", ha="center", va="center", fontsize=22, color="#555555")


# ---------- connections (drawn first, nodes cover their ends) ----------
layers = [
    ([(x, Y_IN) for x in X_IN], 1),
    ([(x, Y_H1) for x in X_H], 2),
    ([(x, Y_H2) for x in X_H], 3),
]
tops = [
    [(x, Y_H1) for x in X_H],
    [(x, Y_H2) for x in X_H],
    [(x, Y_OUT) for x in X_OUT],
]
for (src, k), dst in zip(layers, tops):
    for s in src:
        for t in dst:
            arrow(s, t, R, R)
    bias = (X_BIAS, Y_BIAS[k])
    for t in dst:
        arrow(bias, t, R_BIAS, R)

# ---------- nodes ----------
for x, lab in zip(X_IN, [r"$x_1$", r"$x_j$", r"$x_d$"]):
    node((x, Y_IN), label=lab, label_size=40)
for x in X_H:
    node((x, Y_H1), sigmoid=True)
    node((x, Y_H2), sigmoid=True)
for x in X_OUT:
    node((x, Y_OUT), sigmoid=True)
for k in (1, 2, 3):
    c = (X_BIAS, Y_BIAS[k])
    ax.add_patch(Circle(c, R_BIAS, fc="white", ec=EDGE, lw=LW_NODE, zorder=3))
    t = ax.text(*c, "1", ha="center", va="center", fontsize=30, color="#777777", zorder=6)
    center_ink(fig, ax, t, *c)

# ---------- ellipses between nodes ----------
for y in (Y_IN, Y_H1, Y_H2):
    dots((X_IN[0] + X_IN[1]) / 2 + 3, y - 6)
    dots((X_IN[1] + X_IN[2]) / 2 + 3, y - 6)
dots((X_OUT[0] + X_OUT[1]) / 2, Y_OUT - 40)

# ---------- labels ----------
bold = dict(fontsize=36, ha="center", va="center", zorder=7)
ax.text(165, 935, r"$\mathbf{W}^{(1)}$", **bold)
ax.text(165, 595, r"$\mathbf{W}^{(2)}$", **bold)
ax.text(290, 220, r"$\mathbf{W}^{(3)}$", **bold)
ax.text(1050, 840, r"$\mathbf{b}^{(1)}$", **bold)
ax.text(1040, 545, r"$\mathbf{b}^{(2)}$", **bold)
ax.text(955, 215, r"$\mathbf{b}^{(3)}$", **bold)
ax.text(105, 730, r"$\mathbf{h}^{(1)}(\mathbf{x})$", fontsize=30, ha="center", va="center", zorder=7)
ax.text(105, 440, r"$\mathbf{h}^{(2)}(\mathbf{x})$", fontsize=30, ha="center", va="center", zorder=7)

fig.savefig(f"{OUT}/s1-mlp-two-hidden.svg", facecolor="white")
fig.savefig(f"{OUT}/s1-mlp-two-hidden.png", dpi=250, facecolor="white")
print("wrote", OUT)
