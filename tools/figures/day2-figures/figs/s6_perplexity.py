"""S6 · Loss and perplexity are the same information on two scales: PPL = e^L."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

L = np.linspace(0, 4, 300)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(L, np.exp(L), color=BLUE, lw=2.6, zorder=2)
pts = [(0, "0", "1", (0.1, 4.0), "left"), (1, "1", "2.7", (1.0, 6.5), "center"),
       (np.log(10), "2.3", "10", (2.2, 13.5), "right"), (np.log(40), "3.7", "40", (3.55, 41), "right")]
for l, ls, ppl, (tx, ty), ha in pts:
    ax.plot([l], [np.exp(l)], "o", color=BLUE, ms=7, zorder=3, clip_on=False)
    ax.text(tx, ty, rf"$\mathcal{{L}} = {ls}\ \rightarrow\ $PPL {ppl}", ha=ha, fontsize=SMALL)
ax.set_xlim(0, 4.15); ax.set_ylim(0, 57)
arrow_axes(ax, r"loss $\mathcal{L}$  (average $-\ln p$ per token)", r"perplexity $= e^{\mathcal{L}}$")
soft_grid(ax)
fig.tight_layout()
save(fig, "s6_perplexity")
