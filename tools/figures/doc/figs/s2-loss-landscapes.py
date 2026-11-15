"""s2-loss-landscapes (house style): left, a convex loss (classical ML, e.g. logistic regression): one bowl, one
minimum. Right, an illustrative non-convex loss (a neural network): several minima and saddles.
Loss surface plus its contours on the floor; BLUE = convex, PLUM = non-convex. Titles go in the caption."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from nn_style import BLUE, PLUM
from s1_common import OUT, tint

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"

g = np.linspace(-3, 3, 121)
A, B = np.meshgrid(g, g)
convex = 0.5 * (A ** 2 + 1.4 * B ** 2)
rough = (0.18 * (A ** 2 + B ** 2) + 1.6
         - 1.5 * np.exp(-((A - 0.3) ** 2 + (B + 0.2) ** 2) / 0.6)
         - 1.0 * np.exp(-((A + 1.6) ** 2 + (B - 1.3) ** 2) / 0.5)
         - 0.9 * np.exp(-((A - 1.7) ** 2 + (B - 1.4) ** 2) / 0.4)
         - 0.8 * np.exp(-((A + 1.2) ** 2 + (B + 1.8) ** 2) / 0.5)
         + 0.5 * np.sin(1.6 * A) * np.cos(1.4 * B))

fig = plt.figure(figsize=(13, 5.6), dpi=150)
for k, (F, col) in enumerate(((convex, BLUE), (rough, PLUM))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    cmap = LinearSegmentedColormap.from_list("m", [col, tint(col, 0.08)])
    off = F.min() - 0.45 * (F.max() - F.min())
    ax.plot_surface(A, B, F, cmap=cmap, linewidth=0, antialiased=True, rstride=2, cstride=2, alpha=0.95)
    ax.contour(A, B, F, levels=14, zdir="z", offset=off, cmap=cmap, linewidths=1.3)
    ax.set_zlim(off, F.max())
    ax.view_init(elev=26, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(r"$\theta_1$", fontsize=22, labelpad=-8)
    ax.set_ylabel(r"$\theta_2$", fontsize=22, labelpad=-8)
    ax.set_zlabel(r"$\mathcal{L}$", fontsize=24, labelpad=-8)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("#d0d0d0"); a.line.set_color("#111111")
    ax.grid(False)
plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.0)
fig.savefig(f"{OUT}/s2-loss-landscapes.svg", facecolor="white", bbox_inches="tight")
fig.savefig(f"{OUT}/s2-loss-landscapes.png", dpi=250, facecolor="white", bbox_inches="tight")
