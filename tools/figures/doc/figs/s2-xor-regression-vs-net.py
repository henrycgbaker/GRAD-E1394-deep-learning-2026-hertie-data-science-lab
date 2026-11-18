"""s2-xor-regression-vs-net: how a regression and a neural net each solve XOR.
Top row, regression: you add the interaction x1*x2 by hand. In the input space the boundary is curved
(2x1 + 2x2 - 5x1x2 = 0.6, a hyperbola); in the hand-made feature space (x1 + x2, x1 x2) it is one straight line.
Bottom row, neural net: the hidden layer learns its own coordinates h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1)
(= x1 x2 on 0/1 inputs). In the input space the boundary is bent (two parallel cuts); in the hidden space it is
one straight line. Same idea, new coordinates in which a line works; the difference is who builds them.
Run: python s2-xor-regression-vs-net.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from nn_style import BLUE, TEAL, MUTED
OCHRE, INK = "#c9a24f", "#111111"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
P = np.array([(0, 0), (0, 1), (1, 0), (1, 1)]); y = np.array([0, 1, 1, 0])
relu = lambda t: np.maximum(t, 0)
g = np.linspace(-0.3, 1.3, 400); G1, G2 = np.meshgrid(g, g)
f_reg = 2 * G1 + 2 * G2 - 5 * G1 * G2 - 0.6                      # > 0 -> class 1
f_net = 2 * relu(G1 + G2) - 4 * relu(G1 + G2 - 1) - 1


def points(ax, X, jitter=False):
    for (a, b), c in zip(X, y):
        ax.scatter(a, b, s=260, c=TEAL if c else BLUE, marker="o" if c else "s", edgecolors="white",
                   linewidths=1.5, zorder=5)


def input_panel(ax, F, title):
    ax.contourf(G1, G2, F, levels=[-99, 0, 99], colors=["#e7eef5", "#e5f1ee"], zorder=0)
    ax.contour(G1, G2, F, levels=[0], colors=[OCHRE], linewidths=3)
    points(ax, P)
    ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.3, 1.3); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel(r"$x_1$", fontsize=17); ax.set_ylabel(r"$x_2$", fontsize=17, rotation=0, labelpad=12)
    ax.set_title(title, fontsize=15, color=INK)


def feature_panel(ax, Z, xl, yl, title, line):
    s = np.linspace(-0.3, 2.3, 50)
    ax.fill_between(s, -1, line(s), color="#e5f1ee", zorder=0)
    ax.fill_between(s, line(s), 2, color="#e7eef5", zorder=0)
    ax.plot(s, line(s), color=OCHRE, lw=3)
    pts = {}
    for (a, b), c in zip(Z, y):
        pts.setdefault((round(a, 3), round(b, 3)), []).append(c)
    for (a, b), cs in pts.items():
        ax.scatter(a, b, s=260, c=TEAL if cs[0] else BLUE, marker="o" if cs[0] else "s", edgecolors="white",
                   linewidths=1.5, zorder=5)
        if len(cs) > 1:
            ax.text(a + 0.12, b - 0.02, rf"$\times{len(cs)}$", fontsize=14, va="center", color=MUTED)
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.3, 1.3)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1])
    ax.set_xlabel(xl, fontsize=17); ax.set_ylabel(yl, fontsize=17, rotation=0, labelpad=16)
    ax.set_title(title, fontsize=15, color=INK)


fig, axs = plt.subplots(2, 2, figsize=(11.5, 10.5), gridspec_kw=dict(hspace=0.42, wspace=0.5))
input_panel(axs[0, 0], f_reg, r"$\mathrm{input\ space:\ a\ curved\ boundary}$")
Zr = np.column_stack([P.sum(1), P[:, 0] * P[:, 1]])
feature_panel(axs[0, 1], Zr, r"$x_1 + x_2$", r"$x_1 x_2$", r"$\mathrm{your\ features:\ one\ straight\ line}$",
              lambda s: (2 * s - 0.6) / 5)
input_panel(axs[1, 0], f_net, r"$\mathrm{input\ space:\ a\ bent\ boundary}$")
Zn = np.column_stack([relu(P.sum(1)), relu(P.sum(1) - 1)])
feature_panel(axs[1, 1], Zn, r"$h_1$", r"$h_2$", r"$\mathrm{learned\ features:\ one\ straight\ line}$",
              lambda s: (2 * s - 1) / 4)
fig.text(0.5, 0.955, r"$\mathbf{Regression}:\ \mathrm{you\ add}\ x_1 x_2\ \mathrm{by\ hand}$", fontsize=19, ha="center")
fig.text(0.5, 0.475, r"$\mathbf{Neural\ net}:\ \mathrm{the\ hidden\ layer\ builds}\ h_1, h_2\ \mathrm{itself}$", fontsize=19, ha="center")
for r in (0, 1):   # arrow between panels
    fig.patches.append(plt.matplotlib.patches.FancyArrowPatch((0.47, 0.72 - r * 0.47), (0.53, 0.72 - r * 0.47),
                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=26, color=MUTED, lw=2))
fig.savefig(os.path.join(OUT, "s2-xor-regression-vs-net.png"), dpi=200, facecolor="white", bbox_inches="tight")
fig.savefig(os.path.join(OUT, "s2-xor-regression-vs-net.svg"), facecolor="white", bbox_inches="tight")
print("wrote", OUT)
