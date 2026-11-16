"""s4-receptive-field-3d: the receptive field in 2D, drawn as stacked sheets in perspective (stride 1, 3 x 3 kernels).
input 9 x 9 -> layer 1 7 x 7 -> layer 2 5 x 5 -> layer 3 3 x 3. One top unit (centre of layer 3) in gold; on each
sheet below, the cells it depends on are filled gold (3 x 3, then 5 x 5, then 7 x 7), with the corners of each gold
region joined to the gold region above, so the field reads as a pyramid widening downwards."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
OUT = os.path.dirname(os.path.abspath(__file__))
OCHRE, GOLDF, EDGE, MUTED, INK = "#c9a24f", "#ecd9a8", "#9aa3ad", "#808080", "#111111"
ex, ey = np.array([1.0, -0.22]), np.array([0.7, 0.42])
GAP = 4.2
sizes = [9, 7, 5, 3]


def pt(L, i, j):                       # layer L, row i, col j (fractional ok); sheets centred on one axis
    n = sizes[L]
    off = (9 - n) / 2
    return np.array([0.0, L * GAP]) + (j + off) * ex * 0.62 + (9 - i - off) * ey * 0.62


fig, ax = plt.subplots(figsize=(10, 9.5)); ax.set_aspect("equal"); ax.axis("off")
regions = {3: (1, 1, 1), 2: (1, 1, 3), 1: (1, 1, 5), 0: (1, 1, 7)}   # (row0, col0, size) in each sheet's own grid
for L in range(4):
    n = sizes[L]
    r0, c0, k = regions[L]
    for i in range(n):
        for j in range(n):
            on = r0 <= i < r0 + k and c0 <= j < c0 + k
            fc = (OCHRE if L == 3 else GOLDF) if on else ("#eeeeee" if L == 0 else "white")
            q = [pt(L, i, j), pt(L, i, j + 1), pt(L, i + 1, j + 1), pt(L, i + 1, j)]
            ax.add_patch(Polygon(q, closed=True, fc=fc, ec=EDGE, lw=0.9, zorder=2 + 4 * L))
    q = [pt(L, 0, 0), pt(L, 0, n), pt(L, n, n), pt(L, n, 0)]
    ax.add_patch(Polygon(q, closed=True, fc="none", ec=INK, lw=1.6, zorder=3 + 4 * L))
    q = [pt(L, r0, c0), pt(L, r0, c0 + k), pt(L, r0 + k, c0 + k), pt(L, r0 + k, c0)]
    ax.add_patch(Polygon(q, closed=True, fc="none", ec=OCHRE, lw=3, zorder=4 + 4 * L))
    names = ["input", "layer 1", "layer 2", "layer 3"]
    ax.text(*(pt(L, n / 2, 0) + np.array([-1.0, 0])), names[L], ha="right", va="center", fontsize=17, color=MUTED)
    if L:
        ax.text(pt(0, 4.5, 9)[0] + 1.6, pt(L, n / 2, n / 2)[1],
                "one unit sees " + f"${[3, 5, 7][L - 1]} \\times {[3, 5, 7][L - 1]}$" + " inputs", ha="left", va="center", fontsize=16,
                color=INK if L == 3 else MUTED)
    ax.text(*(pt(L, n, n) + np.array([0.3, -0.15])), f"${n} \\times {n}$", fontsize=14, color=MUTED, ha="left", va="center")
# pyramid edges: corners of each gold region to the corners of the gold region above
for L in range(3):
    r0, c0, k = regions[L]; R0, C0, K = regions[L + 1]
    for (a, b), (A, B) in zip(((r0, c0), (r0, c0 + k), (r0 + k, c0 + k), (r0 + k, c0)),
                              ((R0, C0), (R0, C0 + K), (R0 + K, C0 + K), (R0 + K, C0))):
        p, q = pt(L, a, b), pt(L + 1, A, B)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=OCHRE, lw=1.4, ls=(0, (4, 3)), zorder=30)
ax.set_xlim(-3.2, 17); ax.set_ylim(-1.2, 3 * GAP + 3.0)
fig.tight_layout()
for e in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"s4-receptive-field-3d.{e}"), dpi=220)
print("ok")
