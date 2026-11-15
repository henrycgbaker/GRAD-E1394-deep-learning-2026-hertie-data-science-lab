"""s3-training-curves: the four classic shapes of training (solid) and validation (dashed) loss.
Schematic curves; panel tags only, the explanation lives in the caption."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW
from s34_common import BLUE, TERRA, MUTED, OUT

t = np.linspace(0, 1, 300)
rng = np.random.default_rng(3)
spikes = np.cumsum(rng.normal(0, 1, 300))
te = np.linspace(0, 1, 40)            # lr too high: one jagged point per epoch, drifting up
osc = np.interp(t, te, 0.07 * (0.6 + 1.6 * te) * np.sign(np.sin(np.pi * np.arange(40) / 1.0 + 0.5))
                + 0.05 * rng.normal(size=40))
panels = [
    ("underfitting", 0.35 + 0.6 * np.exp(-1.6 * t), 0.39 + 0.6 * np.exp(-1.5 * t)),
    ("overfitting", 0.05 + 0.75 * np.exp(-9 * t), 0.24 + 0.56 * np.exp(-9 * t) + 0.32 * t ** 1.3),
    (r"too\ high\ \eta", 0.55 + 0.12 * t + osc, 0.6 + 0.14 * t + osc + 0.02),
    (r"too\ low\ \eta", 0.92 - 0.24 * t, 0.93 - 0.22 * t),
]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.0))
fig.subplots_adjust(wspace=0.18)
for k, (ax, (name, tr, va)) in enumerate(zip(axs, panels)):
    arrow_axes(ax, (0, 1.05), (0, 1.08), xlabel=r"$\mathrm{epoch}$",
               ylabel=r"$\mathcal{L}$" if k == 0 else None)
    ax.plot(t, tr, color=BLUE, lw=LW, solid_capstyle="round", label=r"$\mathrm{training}$")
    ax.plot(t, va, color=TERRA, lw=LW, ls=(0, (4, 2.2)), label=r"$\mathrm{validation}$")
    ax.text(0.97, 1.05, rf"$\mathrm{{{name}}}$", transform=ax.transAxes, ha="right", va="top",
            fontsize=22, color=MUTED)
    if k == 0:
        ax.legend(frameon=False, fontsize=19, loc="lower left", bbox_to_anchor=(0.02, 0.0))
save(fig, "s3-training-curves", OUT)
