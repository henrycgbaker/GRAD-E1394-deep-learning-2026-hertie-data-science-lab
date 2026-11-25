"""S6 · The sinusoidal positional encoding P as a heat map (d = 64, positions 0-127).
Each column is a position, each row one sine dimension 2i:
P[pos, 2i] = sin(pos / 10000^(2i/d)). (The cosine dimensions 2i+1 are the same waves a
quarter turn later; leaving them out avoids a striped picture.) Low dimensions oscillate
fast, high ones slowly, so every position gets a unique column. Diverging scale."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

n, d = 128, 64
pos = np.arange(n)[:, None]
i2 = np.arange(0, d, 2)[None, :]                 # the even (sine) dimensions 2i
S = np.sin(pos / 10000 ** (i2 / d))              # (n, d/2)

fig, ax = plt.subplots(figsize=(8.6, 4.4))
im = ax.imshow(S.T, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto", origin="upper",
               interpolation="nearest", extent=(-0.5, n - 0.5, d - 1, -1))
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel(r"position $\mathrm{pos}$")
ax.set_ylabel(r"dimension $2i$ (sine)")
ax.set_xticks([0, 32, 64, 96, 127])
ax.set_yticks([0, 16, 32, 48, 62])
ax.tick_params(direction="out", length=4, width=1.2)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, ticks=[-1, 0, 1])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0)
save(fig, "s6_sinusoidal_pe")
