"""
v2: no w arrow; z>0 / z<0 in small white boxes (3-D too).
s1-hyperplane-2d / s1-hyperplane-3d: a single neuron is a linear classifier.
2-D: the line z = x w + b = 0 splits the plane; w (layer-1 blue) is normal to it; z > 0 on one side.
3-D: the same with three inputs: the boundary is a plane.
Class 0 = blue circles, class 1 = red triangles (house convention). Run: python s1-hyperplane-v2.py [outdir]
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
from plot_style import arrow_axes, save, BLUE, RED, GREY

OUT = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.dirname(__import__("os").path.abspath(__file__))
matplotlib.rcParams["mathtext.fontset"] = "cm"
rng = np.random.default_rng(3)
TINT0, TINT1 = "#e8eef4", "#f6e3e3"          # pale side shading (class 0 / class 1)


def key(fig, y=0.02):
    for x, cls, lab in ((0.34, 0, r"$\mathrm{class}\ 0$"), (0.56, 1, r"$\mathrm{class}\ 1$")):
        fig.add_artist(matplotlib.lines.Line2D([x], [y + 0.012], marker="^" if cls else "o", ms=14, mfc="white",
                                                 mec=RED if cls else BLUE, mew=3, transform=fig.transFigure))
        fig.text(x + 0.02, y + 0.012, lab, fontsize=20, va="center")


# ------------------------------------------------------------------ 2-D
w = np.array([1.0, 0.8]); b = -3.1
X = rng.uniform(0, 3.4, size=(70, 2))
z = X @ w + b
X, z = X[np.abs(z) > 0.25], z[np.abs(z) > 0.25]                  # a small margin, for clarity
fig, ax = plt.subplots(figsize=(7.4, 7.0))
fig.subplots_adjust(bottom=0.16)
arrow_axes(ax, (0, 3.6), (0, 3.6), xticks=(), yticks=(), xlabel=r"$x_1$", ylabel=r"$x_2$")
xx = np.linspace(0, 3.6, 2)
yy = (-b - w[0] * xx) / w[1]
ax.fill_between(xx, yy, -1, color=TINT0, zorder=0)
ax.fill_between(xx, yy, 5, color=TINT1, zorder=0)
ax.plot(xx, yy, ls=(0, (6, 4)), lw=3.2, color="#111111", zorder=3)
for (a, c_), zz in zip(X, z):
    ax.plot(a, c_, "^" if zz > 0 else "o", ms=12, mfc="white", mec=RED if zz > 0 else BLUE, mew=2.6, zorder=4)
ax.text(0.62, 3.38, r"$z = \mathbf{x}\mathbf{w} + b = 0$", fontsize=21, ha="left")
ax.text(3.1, 3.25, r"$z>0$", fontsize=22, ha="right", color="#555555", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=1.2), zorder=7)
ax.text(0.2, 0.25, r"$z<0$", fontsize=18, color="#555555", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", lw=1.2), zorder=7)
key(fig)
save(fig, "s1-hyperplane-2d-v2", OUT)

# ------------------------------------------------------------------ 3-D
w3 = np.array([1.0, 0.7, 1.2]); b3 = -4.3
X3 = rng.uniform(0, 3, size=(90, 3))
z3 = X3 @ w3 + b3
X3, z3 = X3[np.abs(z3) > 0.35], z3[np.abs(z3) > 0.35]
fig = plt.figure(figsize=(8, 7.4))
ax = fig.add_axes([0, 0.08, 1, 0.92], projection="3d")
g1, g2 = np.meshgrid(np.linspace(0, 3, 160), np.linspace(0, 3, 160))
g3 = (-b3 - w3[0] * g1 - w3[1] * g2) / w3[2]
g3 = np.where((g3 >= 0) & (g3 <= 3), g3, np.nan)
ax.plot_surface(g1, g2, g3, color="#9a9a9a", alpha=0.35, linewidth=0, shade=False, antialiased=False)
for p, zz in zip(X3, z3):
    ax.scatter(*p, marker="^" if zz > 0 else "o", s=70, facecolors="white", edgecolors=RED if zz > 0 else BLUE,
               linewidths=2.0, depthshade=False)
ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_zlim(0, 3)
ax.set_xlabel(r"$x_1$", fontsize=22, labelpad=4); ax.set_ylabel(r"$x_2$", fontsize=22, labelpad=4)
ax.set_zlabel(r"$x_3$", fontsize=22, labelpad=4)
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    a.pane.set_facecolor("white"); a.pane.set_edgecolor("#cccccc")
ax.view_init(elev=18, azim=-58)
ax.text2D(0.12, 0.22, r"$z<0$", transform=ax.transAxes, fontsize=18, color="#555555", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", lw=1.2), zorder=7)
ax.text2D(0.80, 0.80, r"$z>0$", transform=ax.transAxes, fontsize=18, color="#555555", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", lw=1.2), zorder=7)
key(fig)
save(fig, "s1-hyperplane-3d-v2", OUT)
print("wrote", OUT)
