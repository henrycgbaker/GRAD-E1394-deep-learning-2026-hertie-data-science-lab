"""S6 · Positional encoding: X_0 = E[ids] + P. The token embeddings say WHAT each token is,
P (gold: the key idea) says WHERE it is; adding them row by row gives the input to the
first block, with the width d unchanged."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.4, 3.9)
W, R = 2.3, 0.55
y0 = 0.95


def mat(x, rows, name, sub, color=None):
    edge = color or INK
    fill = tint(color, 0.14) if color else WHITE
    ax.add_patch(FancyBboxPatch((x, y0), W, 3 * R, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fill, ec=edge, lw=2.2 if color else 1.6, zorder=2))
    for k in (1, 2):
        line(ax, [x, x + W], [y0 + k * R] * 2, color=RULE, lw=1.0, z=3)
    for k, r in enumerate(rows):
        label(ax, x + W / 2, y0 + (2.5 - k) * R, r, size=BASE, zorder=4)
    label(ax, x + W / 2, y0 + 3 * R + 0.62, name, size=BASE + 2)
    label(ax, x + W / 2, y0 + 3 * R + 0.25, sub, color=color or GREY, size=SMALL + 1)
    label(ax, x + W / 2, y0 - 0.3, r"$n \times d$", color=GREY, size=SMALL + 1)


mat(0.4, ["dog", "bites", "man"], r"$E[\mathrm{ids}]$", "what each token is")
label(ax, 3.15, y0 + 1.5 * R, r"$+$", size=BASE + 8)
mat(3.9, ["position 1", "position 2", "position 3"], r"$P$", "where it is", color=GOLD)
label(ax, 6.65, y0 + 1.5 * R, r"$=$", size=BASE + 8)
mat(7.4, ["dog at 1", "bites at 2", "man at 3"], r"$X_0$", "input to the first block")

save(fig, "s6_positional_add")
