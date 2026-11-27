"""S7 · Temperature scaling on one input. The same logits z, divided by T before the softmax:
T = 1 is the original (overconfident) model, T = 2 flattens the probabilities. The order of
the classes, and so the predicted label (accent), does not change."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

z = np.array([3.0, 1.2, 0.6, -0.4])
classes = ["pro", "neutral", "anti", "off-topic"]
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True, gridspec_kw={"wspace": 0.18})
for ax, T in zip(axes, (1, 2)):
    p = softmax(z / T)
    cols = [BLUE if k == p.argmax() else tint(INK, 0.25) for k in range(len(p))]
    ax.bar(range(len(p)), p, color=cols, width=0.62, zorder=2)
    for k, v in enumerate(p):
        ax.text(k, v + 0.03, f"{v:.2f}", ha="center", fontsize=SMALL, color=INK)
    ax.set_xticks(range(len(p)))
    ax.set_xticklabels(classes, fontsize=SMALL + 1)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title(rf"$\mathrm{{softmax}}(\mathbf{{z}} / T)$,  $T = {T}$", fontsize=BASE,
                 color=INK if T == 2 else GREY)
    arrow_axes(ax)
    ax.tick_params(axis="x", length=0)
    print(T, p.round(3))
axes[0].set_ylabel(r"$\hat{p}$")
save(fig, "s7_temperature")
