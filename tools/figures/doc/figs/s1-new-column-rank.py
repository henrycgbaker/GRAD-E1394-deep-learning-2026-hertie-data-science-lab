"""s1-new-column-rank: the data table with the neuron's output added as a column, twice.
Without the squash the new column z = xw + b is a linear combination of the old ones (no new direction);
with the squash h = sigma(z) it is not (a genuinely new direction for the next layer to use)."""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from nn_style import BLUE, MUTED
RED, INK = "#b3302f", "#111111"
OUT = os.path.dirname(os.path.abspath(__file__))
w, b = np.array([6.0, 6.0]), -8.4
rows = np.array([(0.15, 0.20), (0.85, 0.30), (0.40, 0.90), (0.80, 0.90), (0.95, 0.75)])
z = rows @ w + b
h = 1 / (1 + np.exp(-z))
one = np.ones(len(rows))
r_lin = np.linalg.matrix_rank(np.column_stack([one, rows, z]))
r_sq = np.linalg.matrix_rank(np.column_stack([one, rows, h]))
print("ranks", r_lin, r_sq)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
def table(ax, newcol, name, sub, col, title, verdict, vcol):
    ax.set_xlim(0, 3.3); ax.set_ylim(-1.0, 7.2); ax.axis("off")
    ax.set_title(title, fontsize=19, pad=8)
    hdr = [r"$x_1$", r"$x_2$", name]; subs = [r"$\mathrm{income}$", r"$\mathrm{urban}$", sub]
    for j in range(3):
        ax.text(0.5 + j * 1.05, 6.35, hdr[j], fontsize=20, ha="center", color=col if j == 2 else INK)
        ax.text(0.5 + j * 1.05, 5.8, subs[j], fontsize=13, ha="center", color=MUTED)
    for i, ((a, c), v) in enumerate(zip(rows, newcol)):
        yy = 4.8 - i * 1.0
        for j, val in enumerate((a, c, v)):
            fc = "#f4f4f4" if j < 2 else "#ffffff"
            ax.add_patch(Rectangle((0.05 + j * 1.05, yy - 0.42), 0.9, 0.84, fc=fc,
                                   ec=col if j == 2 else "#8a8a8a", lw=2.2 if j == 2 else 1.4))
            ax.text(0.5 + j * 1.05, yy, rf"${val:.2f}$", fontsize=17, ha="center", va="center", color=INK)
    ax.text(1.62, -0.55, verdict, fontsize=16, ha="center", color=vcol)
table(axs[0], z, r"$z$", r"$6x_1 + 6x_2 - 8.4$", BLUE, r"$\mathbf{without\ the\ squash}$",
      r"$\mathrm{rank}\,[\mathbf{1},x_1,x_2,z] = %d:\ \mathrm{nothing\ new}$" % r_lin, BLUE)
table(axs[1], h, r"$h$", r"$\sigma(6x_1 + 6x_2 - 8.4)$", RED, r"$\mathbf{with\ the\ squash}$",
      r"$\mathrm{rank}\,[\mathbf{1},x_1,x_2,h] = %d:\ \mathrm{a\ new\ direction}$" % r_sq, RED)
fig.savefig(f"{OUT}/s1-new-column-rank.png", dpi=200, facecolor="white", bbox_inches="tight")
fig.savefig(f"{OUT}/s1-new-column-rank.svg", facecolor="white", bbox_inches="tight")
