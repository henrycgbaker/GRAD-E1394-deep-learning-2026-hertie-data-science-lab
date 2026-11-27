"""S6 · The attention (padding) mask, for one padded text of n = 7 (5 real tokens, 2 [PAD]).
Left: the scores; every column whose key is padding is set to -inf (mask = 0).
Right: after the row-wise softmax those columns get weight exactly 0, so padding never
changes a real token's output. Weights use the sequential scale; masked cells are grey."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

toks = ["[CLS]", "the", "minister", "resigned", "[SEP]", "[PAD]", "[PAD]"]
mask = np.array([1, 1, 1, 1, 1, 0, 0])
n, c = len(toks), 0.52
rng = np.random.default_rng(7)
S = rng.normal(0, 1.2, (n, n))
S_masked = np.where(mask[None, :] == 1, S, -np.inf)
Wt = np.exp(S_masked - S_masked.max(1, keepdims=True))
Wt = Wt / Wt.sum(1, keepdims=True)

fig, ax = canvas(12.6, 6.4)


def panel(x0, title, sub, vals, kind):
    y0 = 0.9
    for i in range(n):
        for j in range(n):
            x, y = x0 + j * c, y0 + (n - 1 - i) * c
            if mask[j] == 0:
                ax.add_patch(Rectangle((x, y), c, c, fc=CELL, ec=WHITE, lw=1.2, hatch="///", zorder=2))
                ax.patches[-1].set_edgecolor(RULE)
                txt = r"$-\infty$" if kind == "scores" else "0"
                label(ax, x + c / 2, y + c / 2, txt, color=GREY, size=TINY + 0.5, zorder=3)
            else:
                v = vals[i, j]
                if kind == "scores":
                    fc = DIVERGING(0.5 + v / 6)
                    s = "$%.1f$" % (0.0 if abs(v) < 0.05 else v)
                else:
                    fc = SEQUENTIAL(min(1.0, v / 0.6))
                    s = f"{v:.2f}"[1:] if v < 1 else "1"
                ax.add_patch(Rectangle((x, y), c, c, fc=fc, ec=WHITE, lw=1.2, zorder=2))
                label(ax, x + c / 2, y + c / 2, s, size=TINY, zorder=3,
                      color=WHITE if (kind == "weights" and v > 0.42) else INK)
    ax.add_patch(Rectangle((x0, y0), n * c, n * c, fc="none", ec=INK, lw=1.4, zorder=4))
    # key labels (top) and mask row
    for j, t in enumerate(toks):
        ax.text(x0 + (j + 0.5) * c, y0 + n * c + 0.62, t, rotation=60, ha="left", va="bottom",
                fontsize=TINY + 0.5, color=INK if mask[j] else GREY, rotation_mode="anchor")
        label(ax, x0 + (j + 0.5) * c, y0 + n * c + 0.25, str(mask[j]), size=SMALL,
              color=INK if mask[j] else RED, **(BOLD if not mask[j] else {}))
    label(ax, x0 - 0.12, y0 + n * c + 0.25, "mask", color=GREY, size=SMALL, ha="right")
    label(ax, x0 + n * c / 2, 0.42, title, size=BASE + 1)
    label(ax, x0 + n * c / 2, 0.1, sub, color=GREY, size=SMALL)


def rows(x0):
    y0 = 0.9
    for i, t in enumerate(toks):
        label(ax, x0 - 0.12, y0 + (n - 1 - i) * c + c / 2, t, size=TINY + 0.5, ha="right",
              color=INK if mask[i] else GREY)


rows(1.25)
panel(1.25, "scores + mask", r"$n \times n$, padding keys set to $-\infty$", S_masked, "scores")
arrow(ax, (1.25 + n * c + 0.35, 0.9 + n * c / 2), (1.25 + n * c + 1.25, 0.9 + n * c / 2), color=GREY)
label(ax, 1.25 + n * c + 0.8, 0.9 + n * c / 2 + 0.3, "softmax", color=GREY, size=SMALL)
label(ax, 1.25 + n * c + 0.8, 0.9 + n * c / 2 - 0.3, "each row", color=GREY, size=SMALL)
x2 = 1.25 + n * c + 2.4
rows(x2)
panel(x2, "attention weights", "each row sums to 1; padding gets 0", Wt, "weights")

save(fig, "s6_padding_mask")
