"""S6.5 · New intuition figure: the GPU memory bill for training a 7B-parameter model,
before activations, with every number in 16-bit (2 bytes) as in the slide's table.
Full fine-tuning: weights 14 + gradients 14 + Adam states 28 = 56 GB.
LoRA (r = 8 on four projections in 32 layers, ~8M trainable parameters): the frozen
weights (14 GB) plus ~0.07 GB for the adapters' weights, gradients and Adam states.
QLoRA: the frozen weights in 4 bit (~3.5 GB) plus the same small adapters.
A dashed line marks a 24 GB GPU."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

P = 7e9
adapters = 8.4e6 * (2 + 2 + 4) / 1e9          # weights + grads + Adam, 16-bit: ~0.07 GB
rows = [  # name, [(segment, GB, colour)]
    ("full fine-tuning", [("weights", 14, RULE), ("gradients", 14, tint(RED, 0.55)),
                          ("Adam states", 28, RED)]),
    ("LoRA", [("weights (frozen)", 14, RULE), ("adapters", adapters, BLUE)]),
    ("QLoRA", [("4-bit weights", P * 0.5 / 1e9, RULE), ("adapters", adapters, BLUE)]),
]

fig, ax = plt.subplots(figsize=(9.2, 3.0))
for i, (name, segs) in enumerate(rows):
    y = len(rows) - 1 - i
    left = 0
    for seg, gb, c in segs:
        ax.barh(y, gb, left=left, height=0.55, color=c, edgecolor=WHITE, lw=1.0, zorder=2)
        if gb > 6:
            ax.text(left + gb / 2, y, seg, ha="center", va="center", fontsize=SMALL,
                    color=WHITE if c == RED else INK, zorder=3)
        left += gb
    ax.text(left + 0.8, y, f"{left:.0f} GB" if left > 20 else f"{left:.1f} GB",
            ha="left", va="center", fontsize=BASE, color=INK)
ax.text(10.6, 0, "(weights in 4 bit)", fontsize=SMALL, color=GREY, ha="left",
        va="center")
ax.text(0.4, 0.5, r"trained adapters $\approx$ 0.07 GB", fontsize=SMALL,
        color=BLUE, ha="left", va="center")
ax.axvline(24, color=GREY, lw=1.4, ls=(0, (5, 4)), zorder=1)
ax.text(24.6, 2.45, "24 GB GPU", fontsize=SMALL, color=GREY, ha="left", va="center")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 64)
ax.set_ylim(-0.5, 2.7)
ax.set_xticks([0, 14, 28, 42, 56])
arrow_axes(ax, xlabel="GPU memory for a 7B model, before activations (GB)")
ax.tick_params(axis="y", length=0)
save(fig, "s65_memory")
