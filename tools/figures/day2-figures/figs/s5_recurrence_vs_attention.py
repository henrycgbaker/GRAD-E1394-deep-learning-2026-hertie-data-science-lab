"""S5 · Recurrence vs self-attention, four rows: path between positions (|i-j| hops vs one
hop for every pair), computation (sequential vs all positions at once), cost in length
T (O(T) vs a T x T table: 2x length = 4x work), and order (built in vs none: a set).
Self-attention's side carries the attention colour (TEAL); what it pays is RED."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import itertools
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}
fig, ax = canvas(10.6, 8.4)
cR, cA = 4.4, 8.2                      # column centres
rows = [7.0, 5.15, 3.25, 1.05]         # row centres
names = ["path $i \\to j$", "computation", "cost in length $T$", "order"]

ax.text(cR, 8.15, "recurrence", ha="center", va="center", fontsize=BASE + 2, **BOLD)
ax.text(cA, 8.15, "self-attention", ha="center", va="center", fontsize=BASE + 2,
        color=TEAL, **BOLD)
for y in [7.85, 6.05, 4.2, 2.15]:
    line(ax, [0.2, 10.4], [y, y], color=RULE, lw=1.0)
for y, n in zip(rows, names):
    ax.text(0.25, y, n, ha="left", va="center", fontsize=BASE, **BOLD)

# ---- path ----
y = rows[0] + 0.15
xs = [cR - 1.5 + k for k in range(4)]
for k, x in enumerate(xs):
    node(ax, x, y, 0.22, str(k + 1), lw=1.8, size=BASE - 1)
    if k < 3:
        arrow(ax, (x + 0.22, y), (x + 0.78, y), color=TERRA, lw=2.0, head=11)
label(ax, cR, y - 0.8, r"$|i - j|$ hops: 1 $\to$ 4 takes 3", color=GREY, size=SMALL)
pos = [(cA - 0.55, y + 0.42), (cA + 0.55, y + 0.42), (cA - 0.55, y - 0.28),
       (cA + 0.55, y - 0.28)]
for (a, b) in itertools.combinations(range(4), 2):
    line(ax, [pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=TEAL, lw=1.8, z=1)
for k, (px, py) in enumerate(pos):
    node(ax, px, py, 0.22, str(k + 1), lw=1.8, size=BASE - 1)
label(ax, cA, y - 0.8, "1 hop, for any pair", color=GREY, size=SMALL)

# ---- computation ----
y = rows[1] + 0.2
for k in range(4):
    x = cR - 1.5 + k
    box(ax, x, y + 0.15, 0.62, 0.36, rf"$h_{k + 1}$", edge=INK, lw=1.5, size=BASE - 1)
    if k < 3:
        arrow(ax, (x + 0.31, y + 0.15), (x + 0.69, y + 0.15), color=TERRA, lw=1.8, head=10)
arrow(ax, (cR - 1.7, y - 0.4), (cR + 1.7, y - 0.4), color=GREY, lw=1.2, head=10)
label(ax, cR, y - 0.7, "4 steps, one after another", color=GREY, size=SMALL)
for k in range(4):
    box(ax, cA, y + 0.5 - k * 0.24, 1.5, 0.19, edge=TEAL, fill=tint(TEAL, 0.15), lw=1.4,
        radius=0.04)
arrow(ax, (cA - 1.7, y - 0.4), (cA + 1.7, y - 0.4), color=GREY, lw=1.2, head=10)
label(ax, cA, y - 0.7, "1 step: all positions at once", color=GREY, size=SMALL)

# ---- cost ----
y = rows[2]
for k in range(8):
    ax.add_patch(Rectangle((cR - 1.6 + k * 0.4, y + 0.1), 0.34, 0.34, fc=CELL,
                           ec="#9a9a9a", lw=0.8))
label(ax, cR, y - 0.3, r"$O(T)$", size=BASE + 3)
label(ax, cR, y - 0.7, "one update per position", color=GREY, size=SMALL)
s = 0.17
gx0, gy0 = cA - 1.55, y - 0.8
for i in range(8):
    for j in range(8):
        ax.add_patch(Rectangle((gx0 + j * s, gy0 + i * s), s * 0.9, s * 0.9,
                               fc=tint(TEAL, 0.2), ec=TEAL, lw=0.6))
label(ax, cA + 0.2, y + 0.35, r"$O(T^2)$", size=BASE + 3, ha="left", color=RED)
label(ax, cA + 0.2, y - 0.1, r"a $T \times T$ table", color=GREY, size=SMALL, ha="left")
label(ax, cA + 0.2, y - 0.45, r"2$\times$ length = 4$\times$ work", color=GREY, size=SMALL,
      ha="left")

# ---- order ----
y = rows[3]
label(ax, cR, y + 0.15, "left to right, built in", size=BASE)
label(ax, cA, y + 0.6, "nothing: a set, not a sequence", size=BASE, color=RED)
label(ax, cA, y + 0.1, "the court overturned the ban", color=GREY, size=SMALL, **ITAL)
label(ax, cA, y - 0.22, r"$\equiv$", color=GREY, size=BASE + 2)
label(ax, cA, y - 0.55, "the ban overturned the court", color=GREY, size=SMALL, **ITAL)

save(fig, "s5_recurrence_vs_attention")
