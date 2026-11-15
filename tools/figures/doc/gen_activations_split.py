"""s1-activation-sigmoid / s1-activation-relu: the two panels of s1-activations as separate figures
(each with its derivative), so each sits with its own bullets."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, BLUE, RED, LW
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
sig = lambda z: 1 / (1 + np.exp(-z))
z = np.linspace(-6, 6, 600)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
arrow_axes(ax, (-6, 6.3), (-0.05, 1.12), xticks=(-5, 0, 5), yticks=(0, 0.25, 0.5, 1),
           yticklabels=["0", "0.25", "0.5", "1"], xlabel=r"$z$", title=r"$\mathrm{sigmoid}$")
ax.plot(z, sig(z), color=BLUE, lw=LW, label=r"$\sigma(z)$")
ax.plot(z, sig(z) * (1 - sig(z)), color=RED, lw=LW, ls=(0, (5, 3)), label=r"$\sigma'(z)$")
ax.legend(frameon=False, fontsize=20, loc="upper left")
save(fig, "s1-activation-sigmoid", OUT)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
arrow_axes(ax, (-6, 6.3), (-0.2, 3.3), xticks=(-5, 0, 5), yticks=(0, 1, 2, 3), xlabel=r"$z$", title=r"$\mathrm{ReLU}$")
ax.plot(z, np.maximum(0, z), color=BLUE, lw=LW, label=r"$\mathrm{ReLU}(z)$")
ax.plot(z[z < 0], 0 * z[z < 0], color=RED, lw=LW, ls=(0, (5, 3)), label=r"$\mathrm{ReLU}'(z)$")
ax.plot(z[z > 0], 1 + 0 * z[z > 0], color=RED, lw=LW, ls=(0, (5, 3)))
ax.legend(frameon=False, fontsize=20, loc="upper left")
save(fig, "s1-activation-relu", OUT)
