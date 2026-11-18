"""d1-s2-hyperplane-2d-sigmoid: the 2-D decision-boundary picture (doc figure s1-hyperplane-2d-v2) with the plane
shaded by the activation h = sigmoid(z) instead of two flat tints. Same canvas, points and line as the original,
so on the slide it replaces the original in place on the click that introduces the activation.
Shading as the 'detect' panel of s1-classify-detect-feature (grey, darker = h nearer 1).

    .venv/bin/python tools/figures/day1_s2_hyperplane_sigmoid.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "figures" / "doc"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
from plot_style import BLUE, RED, arrow_axes

matplotlib.rcParams["mathtext.fontset"] = "cm"
rng = np.random.default_rng(3)
BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=1.2)

w = np.array([1.0, 0.8]); b = -3.1
X = rng.uniform(0, 3.4, size=(70, 2))
z = X @ w + b
X, z = X[np.abs(z) > 0.25], z[np.abs(z) > 0.25]
fig, ax = plt.subplots(figsize=(7.4, 7.0))
fig.subplots_adjust(bottom=0.16)
arrow_axes(ax, (0, 3.6), (0, 3.6), xticks=(), yticks=(), xlabel=r"$x_1$", ylabel=r"$x_2$")
g1, g2 = np.meshgrid(np.linspace(0, 3.6, 400), np.linspace(0, 3.6, 400))
H = 1 / (1 + np.exp(-2.2 * (g1 * w[0] + g2 * w[1] + b)))   # steeper than 1 so the ramp is visible at this scale
ax.imshow(H, origin="lower", extent=(0, 3.6, 0, 3.6), cmap="Greys", vmin=-0.15, vmax=1.7, zorder=0, aspect="auto")
xx = np.linspace(0, 3.6, 2)
ax.plot(xx, (-b - w[0] * xx) / w[1], ls=(0, (6, 4)), lw=3.2, color="#111111", zorder=3)
for (a, c_), zz in zip(X, z):
    ax.plot(a, c_, "^" if zz > 0 else "o", ms=12, mfc="white", mec=RED if zz > 0 else BLUE, mew=2.6, zorder=4)
ax.text(0.62, 3.38, r"$z = \mathbf{x}\mathbf{w} + b = 0$", fontsize=21, ha="left")
ax.text(3.1, 3.25, r"$h \approx 1$", fontsize=22, ha="right", color="#555555", bbox=BOX, zorder=7)
ax.text(0.2, 0.25, r"$h \approx 0$", fontsize=18, color="#555555", bbox=BOX, zorder=7)
for x, cls, lab in ((0.34, 0, r"$\mathrm{class}\ 0$"), (0.56, 1, r"$\mathrm{class}\ 1$")):
    fig.add_artist(matplotlib.lines.Line2D([x], [0.032], marker="^" if cls else "o", ms=14, mfc="white",
                                             mec=RED if cls else BLUE, mew=3, transform=fig.transFigure))
    fig.text(x + 0.02, 0.032, lab, fontsize=20, va="center")
out = ROOT / "assets" / "figures" / "d1-s2-hyperplane-2d-sigmoid.png"
ref = ROOT / "assets" / "figures" / "doc" / "figs" / "s1-hyperplane-2d-v2.png"
fig.savefig(out, dpi=250, facecolor="white", bbox_inches="tight")
from PIL import Image
print(out.name, Image.open(out).size, "original", Image.open(ref).size)
