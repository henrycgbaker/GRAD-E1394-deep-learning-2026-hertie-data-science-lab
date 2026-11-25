"""S7 · Reliability diagram of an overconfident network. Bars: accuracy in each confidence
bin; dashed diagonal: perfect calibration; gold: the gap between stated confidence and
accuracy (overconfidence). Top bin: 'I'm 95 % sure' was right 78 % of the time.
With equally full bins, ECE = mean gap = 0.13."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

edges = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
conf = (edges[:-1] + edges[1:]) / 2            # 0.55 ... 0.95
acc = np.array([0.50, 0.55, 0.60, 0.66, 0.78])
gap = conf - acc
print("gaps", gap, "ECE (equal bins)", gap.mean().round(3))

fig, ax = plt.subplots(figsize=(5.6, 4.8))
w = 0.08
ax.bar(conf, acc - 0.4, bottom=0.4, width=w, color=BLUE, zorder=2)
ax.bar(conf, gap, bottom=acc, width=w, color=tint(GOLD, 0.35), edgecolor=GOLD, lw=1.4,
       zorder=2)
ax.plot([0.5, 1.0], [0.5, 1.0], color="#9a9a9a", lw=2, ls=(0, (5, 4)), zorder=3)
ax.text(0.95, 0.78 - 0.025, "0.78", color=WHITE, ha="center", va="top", fontsize=SMALL)
ax.text(0.95, 0.825, "gap", color=GOLD, ha="center", va="center", fontsize=SMALL)
ax.text(0.62, 0.71, "perfect\ncalibration", color=GREY, ha="center", fontsize=SMALL,
        rotation=0, linespacing=1.15)
ax.text(0.515, 0.97, r"ECE $\approx 0.13$", color=INK, fontsize=BASE, va="top")

ax.set_xlim(0.5, 1.0)
ax.set_ylim(0.4, 1.0)
ax.set_xticks(edges)
ax.set_yticks([0.4, 0.6, 0.8, 1.0])
arrow_axes(ax, xlabel="confidence (bin)", ylabel="accuracy")
save(fig, "s7_reliability")
