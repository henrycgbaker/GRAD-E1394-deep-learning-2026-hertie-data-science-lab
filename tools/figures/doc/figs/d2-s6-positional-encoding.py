"""S6: sinusoidal positional encoding P (one row per position), d = 64, positions 0..59.
P[pos, 2i] = sin(pos / 10000^(2i/d)), P[pos, 2i+1] = cos(...). Diverging blue-white-terracotta map on [-1, 1].
Drawn with positions as rows (row convention: row pos of P is added to row pos of X)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from plot_style import save
from d2_common import OUT, BLUE, TERRA, mtick

d, n = 64, 60
pos = np.arange(n)[:, None]
i = np.arange(d // 2)[None, :]
ang = pos / 10000 ** (2 * i / d)
P = np.zeros((n, d))
P[:, 0::2], P[:, 1::2] = np.sin(ang), np.cos(ang)

cmap = LinearSegmentedColormap.from_list("bwt", [BLUE, "#ffffff", TERRA])
fig, ax = plt.subplots(figsize=(7.6, 6.2))
im = ax.imshow(P, cmap=cmap, vmin=-1, vmax=1, aspect="auto", interpolation="nearest",
               extent=(-0.5, d - 0.5, n - 0.5, -0.5))
ax.set_ylim(n - 0.5, -0.5)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks([0, 16, 32, 48, 63]); ax.set_xticklabels(mtick([0, 16, 32, 48, 63]), fontsize=17)
ax.set_yticks([0, 10, 20, 30, 40, 50]); ax.set_yticklabels(mtick([0, 10, 20, 30, 40, 50]), fontsize=17)
ax.tick_params(length=5, width=1.6)
ax.set_xlabel(r"$\mathrm{dimension}$", fontsize=24)
ax.set_ylabel(r"$\mathrm{position}$", fontsize=24)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, ticks=[-1, 0, 1])
cb.ax.set_yticklabels(mtick([-1, 0, 1]), fontsize=17)
cb.outline.set_visible(False)
save(fig, "d2-s6-positional-encoding", OUT)
