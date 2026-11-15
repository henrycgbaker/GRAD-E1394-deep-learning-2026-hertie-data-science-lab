"""S5: vanishing / exploding gradients. The same Jacobian factor applied T-k times:
||J||^(T-k) for ||J|| = 0.9 (vanishing, blue) and 1.1 (exploding, terracotta), log scale. Analytic, no data."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW, GREY
from d2_common import OUT, BLUE, TERRA, mtick

k = np.arange(0, 61)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.axhline(1, color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=1)
ax.plot(k, 1.1 ** k, color=TERRA, lw=LW)
ax.plot(k, 0.9 ** k, color=BLUE, lw=LW)
ax.text(61.5, 1.1 ** 60, r"$\|J\| = 1.1$", fontsize=21, color=TERRA, va="center")
ax.text(61.5, 0.9 ** 60, r"$\|J\| = 0.9$", fontsize=21, color=BLUE, va="center")
yt = [1e-3, 1e-2, 1e-1, 1, 1e1, 1e2]
arrow_axes(ax, (0, 64), (5e-4, 1e3), xticks=[0, 20, 40, 60], yticks=yt, log_y=True,
           xticklabels=mtick([0, 20, 40, 60]),
           yticklabels=[r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$", r"$10^{2}$"],
           xlabel=r"$T-k$", ylabel=r"$\|J\|^{T-k}$")
ax.minorticks_off()
save(fig, "d2-s5-gradient-scale", OUT)
