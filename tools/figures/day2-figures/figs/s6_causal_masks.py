"""S6 · Encoder (full) vs decoder (causal) attention masks on one sentence.
Rows = the token doing the attending (query i), columns = the token attended to (key j).
Allowed cells are TEAL (attention); masked cells are light grey with a cross."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

toks = ["the", "court", "overturned", "the", "ban", "."]
n, c, gap = len(toks), 0.52, 0.04
fig, ax = canvas(10.6, 5.6)

def panel(x0, causal, title):
    y0 = 0.95
    for i in range(n):
        for j in range(n):
            x = x0 + j * c
            y = y0 + (n - 1 - i) * c
            ok = (j <= i) or not causal
            ax.add_patch(Rectangle((x + gap / 2, y + gap / 2), c - gap, c - gap,
                                   fc=tint(TEAL, 0.55) if ok else CELL, ec="none", zorder=2))
            if not ok:
                d = 0.13
                for s in (1, -1):
                    ax.plot([x + c / 2 - d, x + c / 2 + d], [y + c / 2 - s * d, y + c / 2 + s * d],
                            color="#a8a8a8", lw=1.4, zorder=3)
    for i, t in enumerate(toks):   # row labels (queries)
        label(ax, x0 - 0.12, y0 + (n - 1 - i) * c + c / 2, rf"$\it{{{t}}}$" if t != "." else ".",
              ha="right", size=BASE)
    for j, t in enumerate(toks):   # column labels (keys)
        ax.text(x0 + j * c + c / 2, y0 + n * c + 0.1, rf"$\it{{{t}}}$" if t != "." else ".",
                ha="left", va="bottom", rotation=50, rotation_mode="anchor", color=GREY,
                fontsize=SMALL + 1)
    label(ax, x0 + n * c / 2, 0.55, title, size=BASE + 3)

panel(1.55, False, "encoder: no mask")
panel(7.0, True, "decoder: causal mask")
label(ax, 5.3, 0.15, r"row: query $i$ (the token attending)  $\cdot$  column: key $j$ (the token attended to)",
      color=GREY, size=SMALL)
save(fig, "s6_causal_masks")
