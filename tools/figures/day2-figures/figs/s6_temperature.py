"""S6 · Temperature as a sampling knob: the same logits (2, 1, 0) through softmax(z / tau)
at tau = 0.5, 1, 2. Probabilities as BLUE bars; ranking never changes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

z = np.array([2.0, 1.0, 0.0])
taus = [0.5, 1.0, 2.0]
subs = ["sharper", "as the model gave it", "flatter"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, tau, sub in zip(axes, taus, subs):
    p = np.exp(z / tau) / np.exp(z / tau).sum()
    ax.bar(range(3), p, width=0.62, color=tint(BLUE, 0.85), zorder=2)
    for k, v in enumerate(p):
        ax.text(k, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=SMALL)
    ax.set_xticks(range(3), ["A", "B", "C"])
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, 2.6)
    arrow_axes(ax)
    tl = {0.5: "0.5", 1.0: "1", 2.0: "2"}[tau]
    ax.set_title(rf"$\tau = {tl}$" + "\n", fontsize=BASE + 1)
    ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom", color=GREY,
            fontsize=SMALL)
axes[0].set_ylabel(r"probability $\hat{y}$")
fig.text(0.5, -0.04, r"tokens A, B, C with logits $z = (2, 1, 0)$;  $\hat{y} = \mathrm{softmax}(z/\tau)$",
         ha="center", color=GREY, fontsize=SMALL)
fig.tight_layout(w_pad=2.5)
save(fig, "s6_temperature")
