"""S6 · Decoder block of an encoder-decoder model (post-norm, as in the 2017 transformer).
Same grid and conventions as figs/s6_postnorm_block.py (attention teal, residual terracotta,
layer norms grey); the new third sub-layer, cross-attention, and the encoder output that
feeds its keys and values are PURPLE: that is the figure's key idea."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(6.6, 11.9)
cx, rx = 3.7, 5.3
W_sub, W_ln, H = 2.6, 1.55, 0.5
RES = TERRA

label(ax, cx, 0.3, r"$X\ \ (n \times d)$", size=BASE + 4)
label(ax, cx, 11.6, r"$X'\ \ (n \times d)$", size=BASE + 4)

def sublayer(y_branch, y_sub, y_plus, y_ln, title, accent=None):
    dot(ax, cx, y_branch, color=RES, r=0.06)
    arrow(ax, (cx, y_branch), (cx, y_sub - H / 2), color=GREY)
    if accent:
        accent_box(ax, cx, y_sub, W_sub, H, title, color=accent, size=BASE + 2, lw=2.6)
    else:
        box(ax, cx, y_sub, W_sub, H, title, edge=INK, lw=3.0, size=BASE + 2)
    arrow(ax, (cx, y_sub + H / 2), (cx, y_plus - 0.2), color=GREY)
    node(ax, cx, y_plus, 0.2, r"$+$", lw=3.0, size=BASE + 4)
    line(ax, [cx, rx, rx], [y_branch, y_branch, y_plus], color=RES, lw=2.2)
    arrow(ax, (rx, y_plus), (cx + 0.2, y_plus), color=RES, lw=2.2)
    arrow(ax, (cx, y_plus + 0.2), (cx, y_ln - H * 0.4), color=GREY)
    box(ax, cx, y_ln, W_ln, H * 0.8, "layer norm", edge="#a0a0a0", lw=1.8, size=BASE + 1)

arrow(ax, (cx, 0.55), (cx, 0.95), color=GREY, style="-")
sublayer(0.95, 1.85, 2.65, 3.45, "masked self-attention", accent=TEAL)
arrow(ax, (cx, 3.45 + H * 0.4), (cx, 4.35), color=GREY, style="-")
sublayer(4.35, 5.25, 6.05, 6.85, "cross-attention", accent=PURPLE)
arrow(ax, (cx, 6.85 + H * 0.4), (cx, 7.75), color=GREY, style="-")
sublayer(7.75, 8.65, 9.45, 10.25, "MLP,  per token")
arrow(ax, (cx, 10.25 + H * 0.4), (cx, 11.3), color=GREY)

# encoder output -> keys and values of cross-attention
label(ax, 1.25, 5.42, "encoder", color=PURPLE, size=BASE)
label(ax, 1.25, 5.12, "output", color=PURPLE, size=BASE)
label(ax, 1.25, 4.75, r"$K,\ V$", color=GREY, size=SMALL + 1)
arrow(ax, (1.8, 5.25), (cx - W_sub / 2, 5.25), color=PURPLE, lw=2.2)
label(ax, cx - 0.12, 4.82, r"$Q$", color=GREY, size=SMALL + 1, ha="right")

bracket(ax, 0.55, 0.85, 10.6, r"$\times N$", color="#5a5a5a", size=BASE + 8, lw=2.6)

save(fig, "s6_cross_attn_block")
