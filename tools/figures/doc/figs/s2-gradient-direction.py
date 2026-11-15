"""s2-gradient-direction: the gradient as an arrow on the loss surface, two parameters only.
Left: the loss as a surface over (w1, w2). Right: the same loss as contours, seen from above; at the current
parameters the gradient (ochre) points uphill, at right angles to the contour; the update steps the other way
(blue, minus the gradient). With P parameters the picture is the same, in P dimensions.
Run: python s2-gradient-direction.py [outdir]"""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"]})
BLUE, TEAL, PLUM, OCHRE, INK, MUTED = "#5f86a8", "#5f9c92", "#8f739b", "#c9a24f", "#111111", "#808080"

A = np.array([[1.0, 0.45], [0.45, 0.7]])
def L(w1, w2): return 0.5 * (A[0, 0] * w1**2 + 2 * A[0, 1] * w1 * w2 + A[1, 1] * w2**2)
def grad(w): return A @ w
g = np.linspace(-3, 3, 200); W1, W2 = np.meshgrid(g, g); Z = L(W1, W2)
Zs = np.where(Z > 3.2, np.nan, Z)
th = np.array([1.3, 0.9]); gr = grad(th)

fig = plt.figure(figsize=(14, 6.2))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(W1, W2, Zs, cmap="Blues", alpha=0.75, linewidth=0, rstride=4, cstride=4)
ax.contour(W1, W2, Z, levels=10, offset=0, colors=MUTED, linewidths=0.6)
ax.scatter([th[0]], [th[1]], [L(*th)], color=INK, s=60, depthshade=False, zorder=10)
ax.scatter([0], [0], [0], color=TEAL, s=60, depthshade=False)
ax.set_xlabel(r"$w_1$", fontsize=18); ax.set_ylabel(r"$w_2$", fontsize=18); ax.set_zlabel(r"$\mathrm{loss}$", fontsize=18)
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(28, -125)
ax.set_title(r"$\mathrm{the\ loss\ over\ two\ parameters}$", fontsize=20, pad=0)

ax2 = fig.add_subplot(1, 2, 2)
ax2.contour(W1, W2, Z, levels=12, colors=MUTED, linewidths=1.0)
ax2.plot(*th, "o", color=INK, ms=10, zorder=5); ax2.plot(0, 0, "o", color=TEAL, ms=10)
s = 0.6
ax2.annotate("", xy=th + s * gr, xytext=th, arrowprops=dict(arrowstyle="-|>", color=OCHRE, lw=3.5, mutation_scale=28))
ax2.annotate("", xy=th - s * gr, xytext=th, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3.5, mutation_scale=28))
ax2.text(*(th + s * gr + [-0.95, 0.3]), r"$\nabla_\theta \mathcal{L}$", color=OCHRE, fontsize=22)
ax2.text(*(th - s * gr + [-1.55, -0.1]), r"$-\eta\,\nabla_\theta \mathcal{L}$", color=BLUE, fontsize=22)
ax2.text(*(th + [0.15, -0.35]), r"$\theta$", color=INK, fontsize=22)
ax2.text(-0.55, -0.45, r"$\mathrm{minimum}$", color=TEAL, fontsize=16)
ax2.set_xlabel(r"$w_1$", fontsize=18); ax2.set_ylabel(r"$w_2$", fontsize=18)
ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_aspect("equal"); ax2.set_xlim(-3, 3); ax2.set_ylim(-3, 3)
for sp in ax2.spines.values(): sp.set_color("#cccccc")
ax2.set_title(r"$\mathrm{seen\ from\ above}$", fontsize=20)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "s2-gradient-direction.png"), dpi=200); fig.savefig(os.path.join(OUT, "s2-gradient-direction.svg"))
print("ok")
