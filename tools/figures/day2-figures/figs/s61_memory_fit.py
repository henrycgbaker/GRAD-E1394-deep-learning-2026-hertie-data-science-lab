"""S6.1 · Does the model fit? Memory just to load the weights at 16-bit precision
(parameters x 2 bytes) for the models in the model-card table, on a log scale, against
three reference amounts of GPU memory: a free Colab T4 (16 GB), one H100 (80 GB) and a
node of eight H100s (640 GB). For mixture-of-experts models the TOTAL parameters count."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

models = [  # name, parameters
    ("BERT-base", 110e6),
    ("GPT-2 small", 124e6),
    ("ModernBERT-base", 149e6),
    ("Qwen3.5-9B", 9e9),
    ("Qwen3.5-27B", 27e9),
    ("Qwen3.5-397B-A17B", 397e9),
]
gb = [p * 2 / 1e9 for _, p in models]

fig, ax = plt.subplots(figsize=(9.2, 3.9))
y = np.arange(len(models))[::-1]
ax.barh(y, gb, height=0.56, color=tint(BLUE, 0.7), edgecolor=BLUE, lw=1.2, zorder=2)
for yi, g in zip(y, gb):
    txt = f"{g:.2f} GB" if g < 1 else f"{g:,.0f} GB"
    ax.text(g * 1.15, yi, txt, va="center", fontsize=SMALL, color=INK, zorder=4,
            bbox=dict(fc=WHITE, ec="none", pad=1.5))
ax.set_yticks(y)
ax.set_yticklabels([m for m, _ in models])
ax.set_xscale("log")
ax.set_xlim(0.1, 5000)
ax.set_ylim(-0.7, len(models) - 0.1)
ax.set_xticks([0.1, 1, 10, 100, 1000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
ax.minorticks_off()
for g, name in [(16, "Colab T4\n16 GB"), (80, "one H100\n80 GB"), (640, "8 × H100\n640 GB")]:
    ax.axvline(g, color=RED, lw=1.4, ls=(0, (4, 3)), zorder=1)
    ax.text(g, len(models) - 0.05, name.replace("×", r"$\times$"), ha="center",
            va="bottom", fontsize=SMALL, color=RED)
arrow_axes(ax, xlabel="memory to load the weights, 16-bit (GB, log scale)")
ax.tick_params(axis="y", length=0)

save(fig, "s61_memory_fit")
