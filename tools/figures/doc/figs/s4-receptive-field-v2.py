"""s4-receptive-field-v2: receptive fields as a network of nodes (clearer than the bar version).
Left, stride 1: input 9 -> layer 1 (7) -> layer 2 (5) -> layer 3 (3), each unit wired to 3 neighbours below.
Right, stride 2: input 15 -> 7 -> 3 -> 1. One top unit in gold; its cone of connections traced down in gold;
every unit it depends on filled gold. Right of each row: how many inputs ONE unit of that layer sees."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
OUT = os.path.dirname(os.path.abspath(__file__))
OCHRE, GOLDF, GREY, EDGE, MUTED, INK = "#c9a24f", "#ecd9a8", "#d9d9d9", "#9aa3ad", "#808080", "#111111"

def panel(ax, x0, sizes, stride, title, rfs):
    dx, dy, r = 0.62, 1.55, 0.2
    cx = x0 + (sizes[0] - 1) * dx / 2
    rows = []
    for L, n in enumerate(sizes):
        xs = cx + (np.arange(n) - (n - 1) / 2) * dx * (stride ** L if stride > 1 else 1)
        rows.append(xs)
    # active sets, top down
    top = len(sizes) - 1
    act = {top: {sizes[top] // 2}}
    for L in range(top, 0, -1):
        act[L - 1] = {j * stride + d for j in act[L] for d in range(3)}
    for L in range(1, len(sizes)):
        for j in range(sizes[L]):
            for d in range(3):
                i = j * stride + d
                on = j in act[L] and i in act[L - 1]
                ax.plot([rows[L][j], rows[L - 1][i]], [L * dy - r, (L - 1) * dy + r],
                        color=OCHRE if on else "#e6e6e6", lw=2.2 if on else 1.0, zorder=3 if on else 1)
    for L, xs in enumerate(rows):
        for j, x in enumerate(xs):
            on = j in act[L]
            fc = (OCHRE if L == top else GOLDF) if on else ("#eeeeee" if L == 0 else "white")
            ax.add_patch(Circle((x, L * dy), r, fc=fc, ec=OCHRE if on else EDGE, lw=2 if on else 1.2, zorder=5))
    names = ["input", "layer 1", "layer 2", "layer 3"]
    lx = rows[0][0] - 0.7
    for L in range(len(sizes)):
        ax.text(lx, L * dy, names[L], ha="right", va="center", fontsize=15, color=MUTED)
        if L:
            ax.text(rows[0][-1] + 0.7, L * dy, f"each unit here sees {rfs[L - 1]} inputs", ha="left", va="center",
                    fontsize=15, color=INK if L == top else MUTED)
    ax.text(cx, top * dy + 0.85, title, ha="center", fontsize=19)
    ax.text(cx, -0.75, "gold: everything the top unit depends on", ha="center", fontsize=13, color=OCHRE)

fig, ax = plt.subplots(figsize=(18.5, 5)); ax.set_aspect("equal"); ax.axis("off")
panel(ax, 1.6, [9, 7, 5, 3], 1, "stride 1", [3, 5, 7])
panel(ax, 16.2, [15, 7, 3, 1], 2, "stride 2", [3, 7, 15])
ax.set_xlim(-0.5, 31.5); ax.set_ylim(-1.1, 5.7)
fig.tight_layout()
for e in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"s4-receptive-field-v2.{e}"), dpi=220)
print("ok")
