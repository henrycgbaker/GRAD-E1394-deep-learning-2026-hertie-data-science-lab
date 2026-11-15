"""s3-try-it-curves: four training runs (A-D) for the 'what would you change first?' exercise.
A overfitting from ~epoch 10, B stuck at ln 5, C slow and not plateaued, D validation below training."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW, GREY
from s34_common import BLUE, TERRA, MUTED, OUT

ep = np.linspace(0, 40, 400)
L5 = np.log(5)
wig = 0.012 * np.sin(ep * 2.3)
panels = [
    ("A", 0.12 + 1.45 * np.exp(-ep / 4.5), 0.62 + 0.95 * np.exp(-ep / 3.2) + 0.019 * np.maximum(ep - 9, 0) ** 1.1),
    ("B", L5 + wig, L5 + 0.01 + wig[::-1]),
    ("C", 1.55 - 0.009 * ep, 1.57 - 0.0085 * ep),
    ("D", 0.62 + 0.95 * np.exp(-ep / 7), 0.45 + 1.0 * np.exp(-ep / 6.5)),
]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.0))
fig.subplots_adjust(wspace=0.3)
for k, (ax, (name, tr, va)) in enumerate(zip(axs, panels)):
    arrow_axes(ax, (0, 42), (0, 2.05), xticks=(0, 10, 20, 30, 40), yticks=(0, L5),
               yticklabels=["0", r"$\ln 5$"], xlabel=r"$\mathrm{epoch}$",
               ylabel=r"$\mathcal{L}$" if k == 0 else None)
    ax.axhline(L5, color=GREY, lw=1.6, ls=(0, (1, 3)), zorder=0)
    ax.plot(ep, tr, color=BLUE, lw=LW, solid_capstyle="round", label=r"$\mathrm{training}$")
    ax.plot(ep, va, color=TERRA, lw=LW, ls=(0, (4, 2.2)), label=r"$\mathrm{validation}$")
    ax.text(0.97, 1.05, rf"$\mathbf{{{name}}}$", transform=ax.transAxes, ha="right", va="top",
            fontsize=26, color="#111111")
    if k == 2:
        ax.legend(frameon=False, fontsize=19, loc="lower left", bbox_to_anchor=(0.02, 0.0))
save(fig, "s3-try-it-curves", OUT)
