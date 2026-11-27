"""S7 · Memory for a 7B model (weights and optimiser state only), against one 24 GB card.
Bytes per parameter x 7e9: half precision 2 -> 14 GB, 4-bit 0.5 -> 3.5 GB,
QLoRA about 1-2 -> 7-14 GB, full fine-tune with Adam about 16 -> 112 GB."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

P = 7  # billions of parameters
rows = [  # label, bytes/param (lo, hi), fits
    ("inference, half precision", (2, 2), True),
    ("inference, 4-bit", (0.5, 0.5), True),
    ("QLoRA (LoRA on a 4-bit base)", (1, 2), True),
    ("full fine-tune with Adam", (16, 16), False),
]
CARD = 24

fig, ax = plt.subplots(figsize=(11.2, 3.6))
for i, (name, (lo, hi), fits) in enumerate(rows):
    y = len(rows) - 1 - i
    c = BLUE if fits else RED
    if lo == hi:
        ax.barh(y, P * hi, height=0.55, color=tint(c, 0.35), edgecolor=c, lw=1.6)
        txt = f"{P * hi:g} GB" if fits else rf"$\approx${P * hi:g} GB"
    else:  # a range: solid to the low end, lighter to the high end
        ax.barh(y, P * lo, height=0.55, color=tint(c, 0.35), edgecolor=c, lw=1.6)
        ax.barh(y, P * (hi - lo), left=P * lo, height=0.55, color=tint(c, 0.12),
                edgecolor=c, lw=1.6, ls="--")
        txt = f"{P * lo:g}-{P * hi:g} GB"
    ax.text(P * hi + 1.2, y, txt, va="center", fontsize=SMALL, color=INK, zorder=3,
            bbox=dict(fc=WHITE, ec="none", pad=1.5))

ax.axvline(CARD, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=0)
ax.text(CARD + 1.2, len(rows) - 0.45, f"one {CARD} GB card", color=GREY, fontsize=SMALL,
        va="bottom")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 125)
ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
arrow_axes(ax, xlabel="GB of memory (weights and optimiser state)")
ax.tick_params(axis="y", length=0)
ax.get_yticklabels()[0].set_fontfamily("cmb10")

save(fig, "s7_memory_7b")
