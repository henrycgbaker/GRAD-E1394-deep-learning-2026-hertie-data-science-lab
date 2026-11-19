"""s4-fc-unit-3d: the fully connected counterpart of s4-conv-unit-3d (deck only, shown beside it). The same
three stacked 6 x 6 channel grids, but EVERY cell of every channel is wired to the one unit by its own
weight: 108 blue weights (shade = weight value), plus a bias stub. No window. An arrow leads down to a
static 6 x 6 feature map (one cell in gold): a dense layer needs one such unit per cell.
Run: python s4-fc-unit-3d.py [outdir]"""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from PIL import Image
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
BLUE, OCHRE, MUTED, INK, ACT = "#5f86a8", "#c9a24f", "#808080", "#111111", "#b3302f"
def tint(c, a):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c); return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)

T = np.array(Image.open(os.path.join(OUT, "s4-eurosat-highway-1.jpg")).convert("RGB")) / 255.0
P = T[18:24, 20:26, :]                      # 6 x 6 x 3 window of the tile
n, cw = 6, 1.0
ex, ey = np.array([1.0, -0.18]), np.array([0.62, 0.42])     # oblique axes: columns, rows (into the page)
def pt(c, i, j):                            # channel c (0 = top), row i, col j -> 2D
    return np.array([2.0, 2.0 + (2 - c) * 3.4]) + j * cw * ex + (n - i) * cw * ey * 0.55

fig, ax = plt.subplots(figsize=(11, 8.2)); ax.set_aspect("equal"); ax.axis("off")
tints = [(1, .45, .45), (.45, .8, .45), (.45, .6, 1)]
wi, wj = 1, 2                                # window top-left
for c in (2, 1, 0):                          # draw bottom (B) first
    for i in range(n):
        for j in range(n):
            v = P[i, j, c]
            base = np.array(tints[c]); col = 1 - (1 - v) * (1 - base * 0.35) * 0.9
            q = [pt(c, i, j), pt(c, i, j + 1), pt(c, i + 1, j + 1), pt(c, i + 1, j)]
            ax.add_patch(Polygon(q, closed=True, fc=np.clip(col, 0, 1), ec="#9aa3ad", lw=0.8, zorder=2 + 3 * (2 - c)))
    ax.text(*(pt(c, n, 0) + np.array([-0.9, 0.15])), ["R", "G", "B"][c], fontsize=17, color=MUTED, ha="center", va="center")
# the unit
U = np.array([12.4, 9.6]); R = 0.75
rng = np.random.default_rng(3); w = rng.uniform(0.25, 1.0, 108); k = 0
for c in range(3):
    for p in range(n):
        for q in range(n):
            ctr = (pt(c, p, q) + pt(c, p + 1, q + 1)) / 2
            ax.plot([ctr[0], U[0] - R * 0.8], [ctr[1], U[1]], color=tint(BLUE, w[k]), lw=0.9, zorder=20); k += 1
            ax.plot(*ctr, "o", ms=3, color=tint(BLUE, 1), zorder=21)
ax.add_patch(Circle(U, R, fc="white", ec=INK, lw=3.5, zorder=30))
xs = np.linspace(-0.5, 0.5, 50); ax.plot(U[0] + xs, U[1] + 0.45 * np.maximum(xs, 0) * 1.6 - 0.2, color=ACT, lw=2.5, zorder=31)
ax.plot([U[0], U[0]], [U[1] + R, U[1] + R + 0.9], color=BLUE, lw=2.2, zorder=29)
ax.text(U[0] + 0.25, U[1] + R + 1.05, r"$b$", fontsize=18, color=BLUE)
ax.text(U[0] + R + 0.3, U[1], r"$h$", fontsize=22, va="center")
ax.text(7.2, -0.6, r"$\mathbf{input}\ X\ \ (3 \times 6 \times 6)$", fontsize=17, ha="center")
ax.text(7.2, -1.3, r"$\mathrm{every\ cell\ of\ every\ channel:}\ 3 \times 6 \times 6 = 108\ \mathrm{weights}$", fontsize=14, ha="center", color=MUTED)
ax.text(U[0], U[1] - R - 0.7, r"$\mathbf{one\ unit}$", fontsize=17, ha="center")
# output map (static): as in the conv figure, but a dense layer needs one such unit, with its own 108 weights, per cell
MC, MX, MY, G = 0.55, 11.35, 2.3, 6
vals = np.random.default_rng(5).uniform(0.1, 1.0, (G, G))
for i in range(G):
    for j in range(G):
        ax.add_patch(plt.Rectangle((MX + j * MC, MY + (G - 1 - i) * MC), MC, MC, fc=tint(ACT, 0.12 + 0.6 * vals[i, j]), ec="#9aa3ad", lw=1, zorder=30))
ax.add_patch(plt.Rectangle((MX, MY), G * MC, G * MC, fc="none", ec=INK, lw=2.2, zorder=31))
ax.add_patch(plt.Rectangle((MX + 2 * MC, MY + (G - 1) * MC), MC, MC, fc="none", ec=OCHRE, lw=3.2, zorder=32))
ax.annotate("", xy=(MX + 2.5 * MC, MY + G * MC + 0.05), xytext=(U[0] + 0.2 * R, U[1] - 1.0 * R - 1.0),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6), zorder=29)
ax.text(MX + G / 2 * MC, MY - 0.45, r"$\mathrm{feature\ map}\ \ (6 \times 6)$", fontsize=15, ha="center")
ax.text(MX + G / 2 * MC, MY - 1.05, r"$\mathrm{one\ unit\ (108\ weights)\ per\ cell}$", fontsize=12, ha="center", color=MUTED)
ax.set_xlim(0, 15); ax.set_ylim(-1.8, 12)
fig.tight_layout()
for e in ("png", "svg"): fig.savefig(os.path.join(OUT, f"s4-fc-unit-3d.{e}"), dpi=200)
print("ok")
