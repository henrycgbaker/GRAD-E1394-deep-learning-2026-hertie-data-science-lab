"""S6 · Post-norm transformer block (the original 2017 arrangement). Drawn to match
s6_prenorm_block.py (attention teal, residual paths terracotta, layer norms grey) so the
two compare directly: here each layer norm sits AFTER the residual add, on the main path,
so Z = LN(X + MHA(X)) and X' = LN(Z + MLP(Z))."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(5.4, 8.4)
cx, rx = 2.6, 4.2           # main column, residual rail
W_sub, W_ln, H = 2.5, 1.55, 0.5
RES = TERRA

label(ax, cx, 0.3, r"$X\ \ (n \times d)$", size=BASE + 4)
label(ax, cx, 8.1, r"$X'\ \ (n \times d)$", size=BASE + 4)


def sublayer(y_branch, y_sub, y_plus, y_ln, title, accent=None):
    dot(ax, cx, y_branch, color=RES, r=0.06)
    arrow(ax, (cx, y_branch), (cx, y_sub - H / 2), color=GREY)
    if accent:
        accent_box(ax, cx, y_sub, W_sub, H, title, color=accent, size=BASE + 3, lw=2.6)
    else:
        box(ax, cx, y_sub, W_sub, H, title, edge=INK, lw=3.0, size=BASE + 3)
    arrow(ax, (cx, y_sub + H / 2), (cx, y_plus - 0.2), color=GREY)
    node(ax, cx, y_plus, 0.2, r"$+$", lw=3.0, size=BASE + 4)
    line(ax, [cx, rx, rx], [y_branch, y_branch, y_plus], color=RES, lw=2.2)
    arrow(ax, (rx, y_plus), (cx + 0.2, y_plus), color=RES, lw=2.2)
    arrow(ax, (cx, y_plus + 0.2), (cx, y_ln - H * 0.4), color=GREY)
    box(ax, cx, y_ln, W_ln, H * 0.8, "layer norm", edge="#a0a0a0", lw=1.8, size=BASE + 1)


arrow(ax, (cx, 0.55), (cx, 0.95), color=GREY, style="-")
sublayer(0.95, 1.85, 2.75, 3.55, "multi-head attention", accent=TEAL)
arrow(ax, (cx, 3.55 + H * 0.4), (cx, 4.45), color=GREY, style="-")
label(ax, cx - 0.2, 4.45, r"$Z$", color=GREY, size=BASE + 3, ha="right")
sublayer(4.45, 5.35, 6.25, 7.05, "MLP,  per token")
arrow(ax, (cx, 7.05 + H * 0.4), (cx, 7.8), color=GREY)

bracket(ax, 0.55, 0.85, 7.3, r"$\times N$", color="#5a5a5a", size=BASE + 8, lw=2.6)

save(fig, "s6_postnorm_block")
