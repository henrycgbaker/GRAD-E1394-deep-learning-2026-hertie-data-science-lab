"""S6 · Pre-norm transformer block. Drawn to match the post-norm 'code version' figure
already in S6 (attention teal, residual paths terracotta, layer norms grey), so the two
can be compared directly: the only change is where the layer norms sit (before each
sub-layer, on the branch), so the residual path from X to X' is never normalised."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(5.4, 8.4)
cx, rx = 2.6, 4.2           # main column, residual rail
W_sub, W_ln, H = 2.5, 1.55, 0.5
RES = TERRA

label(ax, cx, 0.3, r"$X\ \ (n \times d)$", size=BASE + 4)
label(ax, cx, 8.1, r"$X'\ \ (n \times d)$", size=BASE + 4)

def sublayer(y_branch, y_ln, y_sub, y_plus, title, accent=None):
    dot(ax, cx, y_branch, color=RES, r=0.06)
    arrow(ax, (cx, y_branch), (cx, y_ln - H / 2), color=GREY)
    box(ax, cx, y_ln, W_ln, H * 0.8, "layer norm", edge="#a0a0a0", lw=1.8, size=BASE + 1)
    arrow(ax, (cx, y_ln + H * 0.4), (cx, y_sub - H / 2), color=GREY)
    if accent:
        accent_box(ax, cx, y_sub, W_sub, H, title, color=accent, size=BASE + 3, lw=2.6)
    else:
        box(ax, cx, y_sub, W_sub, H, title, edge=INK, lw=3.0, size=BASE + 3)
    arrow(ax, (cx, y_sub + H / 2), (cx, y_plus - 0.2), color=GREY)
    node(ax, cx, y_plus, 0.2, r"$+$", lw=3.0, size=BASE + 4)
    line(ax, [cx, rx, rx], [y_branch, y_branch, y_plus], color=RES, lw=2.2)
    arrow(ax, (rx, y_plus), (cx + 0.2, y_plus), color=RES, lw=2.2)

arrow(ax, (cx, 0.55), (cx, 0.95), color=GREY, style="-")
sublayer(0.95, 1.75, 2.65, 3.45, "multi-head attention", accent=TEAL)
arrow(ax, (cx, 3.65), (cx, 4.35), color=GREY, style="-")
label(ax, cx - 0.2, 4.35, r"$Z$", color=GREY, size=BASE + 3, ha="right")
sublayer(4.35, 5.15, 6.05, 6.85, "MLP,  per token")
arrow(ax, (cx, 7.05), (cx, 7.8), color=GREY)

bracket(ax, 0.55, 0.85, 7.2, r"$\times N$", color="#5a5a5a", size=BASE + 8, lw=2.6)

save(fig, "s6_prenorm_block")
