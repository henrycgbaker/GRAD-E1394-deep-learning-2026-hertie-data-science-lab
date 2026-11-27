"""S5 · Vanishing and exploding gradients through time. The gradient from step T back to
step k scales like ||J||^(T-k): at ||J|| = 0.9 (BLUE) it falls to about 0.015 after 40
steps and 0.002 after 60; at ||J|| = 1.1 (RED) it grows about 300-fold after 60 steps.
Log scale on the y-axis, so exponential decay/growth are straight lines."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

fig, ax = plt.subplots(figsize=(6.8, 3.9))
s = np.linspace(0, 60, 200)
ax.semilogy(s, 0.9 ** s, color=BLUE)
ax.semilogy(s, 1.1 ** s, color=RED)
ax.axhline(1, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=0)

# the worked numbers from the text
ax.plot([40], [0.9 ** 40], "o", color=BLUE, ms=6, zorder=5)
ax.annotate(r"$0.9^{40} \approx 0.015$", (40, 0.9 ** 40), xytext=(29, 0.0032),
            fontsize=SMALL + 1, color=BLUE, arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
ax.plot([60], [1.1 ** 60], "o", color=RED, ms=6, zorder=5)
ax.annotate(r"$1.1^{60} \approx 300$", (60, 1.1 ** 60), xytext=(38, 900), fontsize=SMALL + 1,
            color=RED, arrowprops=dict(arrowstyle="-", color=GREY, lw=1))

ax.text(61.5, 1.1 ** 60, r"$\|J\| = 1.1$", color=RED, va="center", fontsize=BASE)
ax.text(61.5, 0.9 ** 60, r"$\|J\| = 0.9$", color=BLUE, va="center", fontsize=BASE)
ax.set_xlim(0, 64)
ax.set_ylim(5e-4, 3e3)
ax.set_xticks([0, 20, 40, 60])
ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 1e2, 1e3])
ax.set_yticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1", "10", r"$10^{2}$",
                    r"$10^{3}$"])
ax.minorticks_off()
arrow_axes(ax, xlabel=r"distance in time  $T - k$", ylabel=r"gradient scale  $\|J\|^{T-k}$")
save(fig, "s5_gradient_scale")
