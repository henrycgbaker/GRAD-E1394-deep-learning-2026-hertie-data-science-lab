"""s1-classify-detect-feature: one neuron, read three ways.
(1) classify: a straight line splits input space, z > 0 vs z < 0;
(2) detect: h = sigma(z) is ~1 where the pattern (high income AND urban) is present, ~0 elsewhere;
(3) a new feature: that h is a new column computed from the existing ones."""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import plot_style  # noqa: F401  (fonts)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from nn_style import BLUE, MUTED
RED, INK = "#b3302f", "#111111"
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)
n = 60
X = rng.uniform(0, 1, (n, 2))
w, b = np.array([6.0, 6.0]), -8.4                    # boundary x1 + x2 = 1.4
z = X @ w + b
y = (z > 0).astype(int)
h = 1 / (1 + np.exp(-z))

fig = plt.figure(figsize=(16, 5.6))
axs = [fig.add_axes([0.03 + k * 0.33, 0.1, 0.27, 0.72]) for k in range(3)]
titles = [r"$\mathbf{1.\ classify}$" + "\n" + r"$\mathrm{which\ side\ of\ the\ line?}$",
          r"$\mathbf{2.\ detect}$" + "\n" + r"$\mathrm{is\ the\ pattern\ there?}$",
          r"$\mathbf{3.\ a\ new\ feature}$" + "\n" + r"$h = g(\mathbf{x}\mathbf{w} + b)$"]
for ax, t in zip(axs, titles):
    ax.set_title(t, fontsize=19, pad=12)

def scatter(ax):
    for cls, col in ((0, "#9a9a9a"), (1, RED)):
        m = y == cls
        ax.scatter(X[m, 0], X[m, 1], s=46, color=col, edgecolor="white", lw=0.8, zorder=3)
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, 1.4 - xs, color=BLUE, lw=3.2, zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(r"$x_1\ (\mathrm{income})$", fontsize=16)
    ax.set_ylabel(r"$x_2\ (\mathrm{urban})$", fontsize=16)
    for s in ax.spines.values():
        s.set_color("#999999")

# 1. classify
ax = axs[0]; scatter(ax)
ax.text(0.86, 0.9, r"$z>0$", fontsize=18, color=INK, ha="center")
ax.text(0.16, 0.12, r"$z<0$", fontsize=18, color=INK, ha="center")
ax.text(0.30, 1.0 + 0.0, "", fontsize=1)
ax.text(0.97, 0.35, r"$z = 0$", fontsize=17, color=BLUE, ha="right", va="top")

# 2. detect: shade by h
ax = axs[1]
g1, g2 = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 300))
H = 1 / (1 + np.exp(-(w[0] * g1 + w[1] * g2 + b)))
ax.imshow(H, origin="lower", extent=(0, 1, 0, 1), cmap="Greys", vmin=-0.15, vmax=1.35, zorder=1, aspect="auto")
scatter(ax)
ax.text(0.86, 0.9, r"$h \approx 1$", fontsize=18, color="white", ha="center", zorder=4)
ax.text(0.16, 0.12, r"$h \approx 0$", fontsize=18, color=INK, ha="center", zorder=4)

# 3. a new feature: the data table gains a column
ax = axs[2]
ax.set_xlim(0, 3.3); ax.set_ylim(0, 6.6); ax.axis("off")
rows = [(0.15, 0.20), (0.85, 0.30), (0.40, 0.90), (0.80, 0.90), (0.95, 0.75)]
hdr = [r"$x_1$", r"$x_2$", r"$h$"]
sub = [r"$\mathrm{income}$", r"$\mathrm{urban}$", r"$\mathrm{new}$"]
for j in range(3):
    ax.text(0.5 + j * 1.05, 6.25, hdr[j], fontsize=20, ha="center", color=RED if False else INK)
    ax.text(0.5 + j * 1.05, 5.75, sub[j], fontsize=13, ha="center", color=MUTED)
for i, (a, c) in enumerate(rows):
    yy = 4.7 - i * 1.0
    hv = 1 / (1 + np.exp(-(w[0] * a + w[1] * c + b)))
    for j, v in enumerate((a, c, hv)):
        fc = "#f4f4f4" if j < 2 else plt.cm.Greys((hv + 0.15) / 1.5)
        ax.add_patch(Rectangle((0.05 + j * 1.05, yy - 0.42), 0.9, 0.84, fc=fc, ec="#8a8a8a", lw=1.4))
        ax.text(0.5 + j * 1.05, yy, rf"${v:.2f}$", fontsize=17, ha="center", va="center",
                color="white" if (j == 2 and hv > 0.55) else INK)
ax.add_patch(Rectangle((0.02 + 2 * 1.05, 4.7 - 4.0 - 0.48), 0.96, 5.0 + 0.0, fc="none", ec=RED, lw=0, zorder=0))
ax.text(1.55, -0.25, r"$d = 2\ \mathrm{features\ in} \;\rightarrow\; 1\ \mathrm{new\ feature\ out}$", fontsize=15,
        ha="center", color=MUTED)

for k in range(2):                                    # '=' between the panels: the same neuron, read again
    fig.text(0.315 + k * 0.33, 0.46, r"$=$", fontsize=34, ha="center", va="center", color="#555555")
fig.savefig(f"{OUT}/s1-classify-detect-feature.png", dpi=200, facecolor="white", bbox_inches="tight")
fig.savefig(f"{OUT}/s1-classify-detect-feature.svg", facecolor="white", bbox_inches="tight")
print("ok")
