"""S7: reliability diagram. Observed accuracy per confidence bin (blue bars) against the diagonal;
the overconfidence gap in each bin (ochre) is the key idea. Data read off the original (illustrative)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, GREY
from d2_common import OUT, BLUE, OCHRE, tint, mtick

lo = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
acc = np.array([0.50, 0.55, 0.60, 0.66, 0.78])     # data read off the original
conf = lo + 0.05                                     # bin centres
fig, ax = plt.subplots(figsize=(6.4, 5.4))
w = 0.08
ax.bar(conf, acc - 0.4, bottom=0.4, width=w, color=BLUE, zorder=2)
ax.bar(conf, conf - acc, bottom=acc, width=w, color=tint(OCHRE, 0.45), ec=OCHRE, lw=1.6, zorder=2)
ax.plot([0.5, 1.0], [0.5, 1.0], color=GREY, lw=2.4, ls=(0, (5, 3)), zorder=3)
ax.text(0.95, 0.80, r"$0.78$", ha="center", va="bottom", fontsize=17, color="white", zorder=4)
arrow_axes(ax, (0.5, 1.0), (0.4, 1.0), xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yticks=[0.4, 0.6, 0.8, 1.0],
           xticklabels=mtick([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "{:.1f}"),
           yticklabels=mtick([0.4, 0.6, 0.8, 1.0], "{:.1f}"),
           xlabel=r"$\mathrm{confidence}$", ylabel=r"$\mathrm{accuracy}$")
save(fig, "d2-s7-reliability", OUT)
