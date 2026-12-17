"""s4-conv-unit-3d-slide: the 3D conv unit, animated: the gold 3 x 3 x 3 window slides over all 4 x 4 positions
(same 27 weights each time) and a 4 x 4 feature map fills in, one cell per position (gold = current).
Writes s4-conv-unit-3d-slide.gif and frames s4-conv-unit-3d-slide-1..16.png.
From s4-conv-unit-3d: one convolutional unit on a colour input, in 3D. The input is three stacked 6 x 6 channel
grids (R, G, B, drawn in perspective); one 3 x 3 window is outlined in gold through all three channels; its
27 cells are wired to ONE unit by 27 blue weights (shade = weight value), plus a bias stub.
Run: python s4-conv-unit-3d-slide.py [outdir]"""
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

def draw(wi, wj, filled):
    fig, ax = plt.subplots(figsize=(11, 8.2)); ax.set_aspect("equal"); ax.axis("off")
    for c in (2, 1, 0):                          # draw bottom (B) first
        for i in range(n):
            for j in range(n):
                v = P[i, j, c]
                base = np.array(tints[c]); col = 1 - (1 - v) * (1 - base * 0.35) * 0.9
                q = [pt(c, i, j), pt(c, i, j + 1), pt(c, i + 1, j + 1), pt(c, i + 1, j)]
                ax.add_patch(Polygon(q, closed=True, fc=np.clip(col, 0, 1), ec="#9aa3ad", lw=0.8, zorder=2 + 3 * (2 - c)))
        q = [pt(c, wi, wj), pt(c, wi, wj + 3), pt(c, wi + 3, wj + 3), pt(c, wi + 3, wj)]
        ax.add_patch(Polygon(q, closed=True, fc="none", ec=OCHRE, lw=3.2, zorder=3 + 3 * (2 - c)))
        ax.text(*(pt(c, n, 0) + np.array([-0.9, 0.15])), ["R", "G", "B"][c], fontsize=17, color=MUTED, ha="center", va="center")
    # the unit
    U = np.array([12.4, 9.6]); R = 0.75
    k = 0
    for c in range(3):
        for p in range(3):
            for q in range(3):
                ctr = (pt(c, wi + p, wj + q) + pt(c, wi + p + 1, wj + q + 1)) / 2
                ax.plot([ctr[0], U[0] - R * 0.8], [ctr[1], U[1]], color=tint(BLUE, w[k]), lw=1.4, zorder=20); k += 1
                ax.plot(*ctr, "o", ms=3, color=tint(BLUE, 1), zorder=21)
    ax.add_patch(Circle(U, R, fc="white", ec=INK, lw=3.5, zorder=30))
    xs = np.linspace(-0.5, 0.5, 50); ax.plot(U[0] + xs, U[1] + 0.45 * np.maximum(xs, 0) * 1.6 - 0.2, color=ACT, lw=2.5, zorder=31)
    ax.plot([U[0], U[0]], [U[1] + R, U[1] + R + 0.9], color=BLUE, lw=2.2, zorder=29)
    ax.text(U[0] + 0.25, U[1] + R + 1.05, r"$b$", fontsize=18, color=BLUE)
    ax.text(U[0] + R + 0.3, U[1], r"$h$", fontsize=22, va="center")
    ax.text(7.2, -0.6, r"$\mathbf{input}\ X\ \ (3 \times 6 \times 6)$", fontsize=17, ha="center")
    ax.text(7.2, -1.3, r"$\mathrm{one}\ 3\times3\ \mathrm{window,\ through\ all\ 3\ channels}$", fontsize=14, ha="center", color=MUTED)
    ax.text(U[0], U[1] - R - 0.7, r"$\mathbf{one\ unit}$", fontsize=17, ha="center")
    ax.set_xlim(0, 15); ax.set_ylim(-1.8, 12)
    # output map: one cell per window position, filled as the window slides
    MC, MX, MY = 0.62, 12.0, 3.2
    for i in range(4):
        for j in range(4):
            v = OUTV[i, j]
            fc = tint(ACT, 0.12 + 0.6 * v / OUTV.max()) if (i, j) in filled else "white"
            ax.add_patch(plt.Rectangle((MX + j * MC, MY + (3 - i) * MC), MC, MC, fc=fc, ec="#9aa3ad", lw=1, zorder=30))
    ax.add_patch(plt.Rectangle((MX, MY), 4 * MC, 4 * MC, fc="none", ec=INK, lw=2.2, zorder=31))
    ax.add_patch(plt.Rectangle((MX + wj * MC, MY + (3 - wi) * MC), MC, MC, fc="none", ec=OCHRE, lw=3.2, zorder=32))
    ax.annotate("", xy=(MX + (wj + .5) * MC, MY + 4 * MC + 0.05), xytext=(U[0] + 0.62 * R, U[1] - 0.8 * R),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6), zorder=29)
    ax.text(MX + 2 * MC, MY - 0.45, r"$\mathrm{feature\ map}\ \ (4 \times 4)$", fontsize=15, ha="center")
    ax.set_xlim(0, 15); ax.set_ylim(-1.8, 12)
    fig.tight_layout()
    return fig


tints = [(1, .45, .45), (.45, .8, .45), (.45, .6, 1)]
rng = np.random.default_rng(3); w = rng.uniform(0.25, 1.0, 27)
Wk = w.reshape(3, 3, 3)
OUTV = np.array([[sum((P[i:i + 3, j:j + 3, c] * Wk[c]).sum() for c in range(3)) for j in range(4)] for i in range(4)])
OUTV = OUTV - OUTV.min() + 0.05
frames, filled = [], []
for i in range(4):
    for j in range(4):
        filled.append((i, j))
        fig = draw(i, j, list(filled))
        p = os.path.join(OUT, f"s4-conv-unit-3d-slide-{len(filled)}.png")
        fig.savefig(p, dpi=110); plt.close(fig)
        frames.append(Image.open(p).convert("RGB"))
frames = [f.quantize(colors=128) for f in frames]
frames[0].save(os.path.join(OUT, "s4-conv-unit-3d-slide.gif"), save_all=True, append_images=frames[1:],
               duration=[900] * 15 + [2500], loop=0, optimize=True)
print("ok")
