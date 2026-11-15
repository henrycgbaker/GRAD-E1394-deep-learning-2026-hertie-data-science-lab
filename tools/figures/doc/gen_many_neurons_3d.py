"""s1-many-neurons-3d: the 3-input version of s1-many-neurons (1 -> 2 -> 3 neurons).
Each neuron is a plane through 3-D input space; each region gets a code (h1 h2 h3).
Style matches s1-hyperplane-3d-v2. Class 1 (red triangles) = region 111."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
from nn_style import BLUE, TEAL, PLUM
RED = "#b3302f"
matplotlib.rcParams["mathtext.fontset"] = "cm"
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
L = 3.0
# planes n.x + c = 0, oriented so the class-1 region is n.x + c > 0
PLANES = [(np.array([1.0, 0.25, 0.15]), -1.05, BLUE),
          (np.array([0.2, 1.0, 0.1]), -1.0, TEAL),
          (np.array([-0.45, -0.4, -1.0]), 3.55, PLUM)]

def code(p, k):
    return "".join("1" if n @ p + c > 0 else "0" for n, c, _ in PLANES[:k])

rng = np.random.default_rng(11)
X = rng.uniform(0.05, L - 0.05, size=(900, 3))
ok = np.array([min(abs(n @ p + c) / np.linalg.norm(n) for n, c, _ in PLANES) > 0.2 for p in X])
X = X[ok]
cls = np.array([code(p, 3) == "111" for p in X]).astype(int)
X = np.r_[X[cls == 1][:22], X[cls == 0][:40]]; cls = np.r_[np.ones(22, int), np.zeros(40, int)]

G = rng.uniform(0, L, size=(40000, 3))
box = dict(boxstyle="round,pad=0.18", fc="white", ec="#bbbbbb", lw=1.0)

def plane_surface(ax, n, c, col):
    j = int(np.argmax(np.abs(n))); o = [i for i in range(3) if i != j]
    a, b = np.meshgrid(np.linspace(0, L, 140), np.linspace(0, L, 140))
    v = -(c + n[o[0]] * a + n[o[1]] * b) / n[j]
    v = np.where((v >= 0) & (v <= L), v, np.nan)
    P = [None] * 3; P[o[0]], P[o[1]], P[j] = a, b, v
    ax.plot_surface(*P, color=col, alpha=0.30, linewidth=0, shade=False, antialiased=False)
    return P

counts = []
fig = plt.figure(figsize=(21, 7.6))
for k in (1, 2, 3):
    ax = fig.add_axes([(k - 1) / 3, 0.10, 1 / 3, 0.80], projection="3d")
    codes = np.array([code(p, k) for p in G]); uniq = sorted(set(codes)); counts.append(len(uniq))
    for j, (n, c, col) in enumerate(PLANES[:k]):
        plane_surface(ax, n, c, col)
    for p, c_ in zip(X, cls):
        ax.scatter(*p, marker="^" if c_ else "o", s=70, facecolors="white", edgecolors=RED if c_ else BLUE,
                   linewidths=2.0, depthshade=False)
    for u in uniq:
        pts = G[codes == u]
        if len(pts) < 600: continue
        m = pts[np.argmin(((pts - pts.mean(0)) ** 2).sum(1))]
        ax.text(*m, u, fontsize=15, ha="center", va="center", bbox=box, zorder=20, family="DejaVu Sans Mono")
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
    ax.set_xlabel(r"$x_1$", fontsize=22, labelpad=2); ax.set_ylabel(r"$x_2$", fontsize=22, labelpad=2)
    ax.set_zlabel(r"$x_3$", fontsize=22, labelpad=2)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("#cccccc")
    ax.view_init(elev=18, azim=-58)
    word = "neuron" if k == 1 else "neurons"; pw = "plane" if k == 1 else "planes"
    ax.set_title(rf"$\mathrm{{{k}\ {word}:\ {k}\ {pw},\ {len(uniq)}\ regions}}$", fontsize=24, pad=0, y=1.02)
    for j, (n, c, col) in enumerate(PLANES[:k]):
        fig.text((k - 1) / 3 + 0.04 + 0.045 * j, 0.80, rf"$h_{j+1}$", fontsize=22, color=col)
for x, c_, lab in ((0.40, 0, r"$\mathrm{class}\ 0$"), (0.53, 1, r"$\mathrm{class}\ 1$")):
    fig.add_artist(matplotlib.lines.Line2D([x], [0.045], marker="^" if c_ else "o", ms=14, mfc="white",
                                             mec=RED if c_ else BLUE, mew=3, transform=fig.transFigure))
    fig.text(x + 0.012, 0.045, lab, fontsize=20, va="center")
fig.savefig(f"{OUT}/s1-many-neurons-3d.png", dpi=200, facecolor="white")
print(counts)
