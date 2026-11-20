"""s4-fc-unit-3d: the fully connected counterpart of s4-conv-unit-3d, drawn as a dense layer
really sees its input. The same three 6 x 6 channel grids, flattened into one 108-long vector (R, G, B
segments); every entry wired to the one unit by its own weight; the unit writes one entry of the output
VECTOR h (one unit, 108 weights, per entry), not a cell of a map.
Shown beside it on the deck (deck only).
Run: python s4-fc-unit-3d.py [outdir]"""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch
from PIL import Image
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
BLUE, OCHRE, MUTED, INK, ACT = "#5f86a8", "#c9a24f", "#808080", "#111111", "#b3302f"
def tint(c, a):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c); return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)

T = np.array(Image.open(os.path.join(OUT, "s4-eurosat-highway-1.jpg")).convert("RGB")) / 255.0
P = T[18:24, 20:26, :]
n, cw = 6, 0.62
ex, ey = np.array([1.0, -0.18]), np.array([0.62, 0.42])
def pt(c, i, j):
    return np.array([0.9, 1.4 + (2 - c) * 3.4]) + j * cw * ex + (n - i) * cw * ey * 0.55
tints = [(1, .45, .45), (.45, .8, .45), (.45, .6, 1)]
def cell_col(c, v):
    base = np.array(tints[c]); return np.clip(1 - (1 - v) * (1 - base * 0.35) * 0.9, 0, 1)

fig, ax = plt.subplots(figsize=(11, 8.2)); ax.set_aspect("equal"); ax.axis("off")
for c in (2, 1, 0):
    for i in range(n):
        for j in range(n):
            q = [pt(c, i, j), pt(c, i, j + 1), pt(c, i + 1, j + 1), pt(c, i + 1, j)]
            ax.add_patch(Polygon(q, closed=True, fc=cell_col(c, P[i, j, c]), ec="#9aa3ad", lw=0.8, zorder=2))
    ax.text(*(pt(c, n, 0) + np.array([-0.55, 0.1])), ["R", "G", "B"][c], fontsize=23, color=MUTED, ha="center", va="center")
ax.text(3.0, -0.6, r"$\mathbf{input}\ X\ \ (3 \times 6 \times 6)$", fontsize=23, ha="center")

# flatten arrow
ax.add_patch(FancyArrowPatch((5.3, 3.4), (6.5, 3.4), arrowstyle="-|>", mutation_scale=22, color=MUTED, lw=2))
ax.text(5.9, 3.75, r"$\mathrm{flatten}$", fontsize=20, ha="center", color=MUTED)

# the 108-long vector, top to bottom: R row by row, then G, then B
VX, VW, VTOP, VH = 7.3, 0.55, 11.2, 0.098
k = 0; centres = []
for c in range(3):
    for i in range(n):
        for j in range(n):
            y = VTOP - (k + 1) * VH
            ax.add_patch(plt.Rectangle((VX, y), VW, VH, fc=cell_col(c, P[i, j, c]), ec="#c3c9cf", lw=0.3, zorder=5))
            centres.append((VX + VW, y + VH / 2)); k += 1
    ytop, ybot = VTOP - c * 36 * VH, VTOP - (c + 1) * 36 * VH
    ax.plot([VX - 0.12, VX - 0.12], [ybot + 0.05, ytop - 0.05], color=MUTED, lw=1.2)
    ax.text(VX - 0.3, (ytop + ybot) / 2, ["R", "G", "B"][c], fontsize=19, color=MUTED, ha="right", va="center")
ax.add_patch(plt.Rectangle((VX, VTOP - 108 * VH), VW, 108 * VH, fc="none", ec=INK, lw=1.8, zorder=6))
ax.text(VX + VW / 2, VTOP - 108 * VH - 0.55, r"$\mathbf{x}\ \ (108)$", fontsize=23, ha="center")

# the unit, every entry wired to it
U = np.array([11.3, 7.6]); R = 0.7
rng = np.random.default_rng(3); w = rng.uniform(0.25, 1.0, 108)
for (cx, cy), wk in zip(centres, w):
    ax.plot([cx, U[0] - R * 0.85], [cy, U[1]], color=tint(BLUE, wk), lw=0.7, zorder=4)
ax.add_patch(Circle(U, R, fc="white", ec=INK, lw=3.5, zorder=30))
xs = np.linspace(-0.45, 0.45, 50); ax.plot(U[0] + xs, U[1] + 0.45 * np.maximum(xs, 0) * 1.6 - 0.2, color=ACT, lw=2.5, zorder=31)
ax.plot([U[0], U[0]], [U[1] + R, U[1] + R + 0.9], color=BLUE, lw=2.2, zorder=29)
ax.text(U[0] + 0.25, U[1] + R + 1.0, r"$b$", fontsize=25, color=BLUE)
ax.text(U[0], U[1] - R - 0.6, r"$\mathbf{one\ unit}$", fontsize=23, ha="center", zorder=40, bbox=dict(fc="white", ec="none", pad=1))
ax.text(U[0], U[1] - R - 1.2, r"$108\ \mathrm{weights}$", fontsize=19, ha="center", color=MUTED, zorder=40, bbox=dict(fc="white", ec="none", pad=1))

# output vector h: H entries, this unit's one in gold
H, HC, HX = 16, 0.42, 13.35
HTOP = U[1] + H / 2 * HC
vals = np.random.default_rng(5).uniform(0.1, 1.0, H); me = 5
for e in range(H):
    ax.add_patch(plt.Rectangle((HX, HTOP - (e + 1) * HC), HC, HC, fc=tint(ACT, 0.12 + 0.6 * vals[e]), ec="#9aa3ad", lw=0.8, zorder=30))
ax.add_patch(plt.Rectangle((HX, HTOP - H * HC), HC, H * HC, fc="none", ec=INK, lw=2.0, zorder=31))
ax.add_patch(plt.Rectangle((HX, HTOP - (me + 1) * HC), HC, HC, fc="none", ec=OCHRE, lw=3.0, zorder=32))
ax.annotate("", xy=(HX - 0.05, HTOP - (me + 0.5) * HC), xytext=(U[0] + R + 0.05, U[1] + 0.15),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6), zorder=29)
ax.text(HX + HC / 2, HTOP - H * HC - 0.55, r"$\mathbf{h}\ \ (H)$", fontsize=23, ha="center")
ax.text(HX + HC / 2, HTOP - H * HC - 1.15, r"$\mathrm{one\ unit\ per\ entry}$", fontsize=18, ha="center", color=MUTED)
ax.set_xlim(0, 15); ax.set_ylim(-1.8, 12)
fig.tight_layout()
for e in ("png", "svg"): fig.savefig(os.path.join(OUT, f"s4-fc-unit-3d.{e}"), dpi=200, bbox_inches="tight", pad_inches=0.15)
print("ok")
