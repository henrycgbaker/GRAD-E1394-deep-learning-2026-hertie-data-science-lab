"""S5 · A recurrent cell, drawn once with its loop (left) and unrolled over four steps
(right). The same three weight matrices are reused at every step: input weights W_x
(BLUE, layer-1 weights), the state-to-state weights W_h along the hidden-state path
(TERRA, the path that carries the past forward) and the output weights W_y (PURPLE).
Each hidden node applies tanh (RED glyph, the non-linearity)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

fig, ax = canvas(13.0, 4.6)
R = 0.36
yx, yh, yy = 0.6, 2.25, 3.9


def tanh_node(cx, cy):
    node(ax, cx, cy, R)
    u = np.linspace(-1, 1, 50)
    ax.plot([cx - R * 0.7, cx + R * 0.7], [cy, cy], color=GREY, lw=0.7, ls=":", zorder=4)
    ax.plot([cx, cx], [cy - R * 0.7, cy + R * 0.7], color=GREY, lw=0.7, ls=":", zorder=4)
    ax.plot(cx + u * R * 0.65, cy + np.tanh(2.2 * u) * R * 0.4, color=RED, lw=1.8, zorder=5)


def column(cx, sub, wlabels=True):
    node(ax, cx, yx, R, rf"$x_{{{sub}}}$")
    tanh_node(cx, yh)
    node(ax, cx, yy, R, rf"$\hat{{y}}_{{{sub}}}$")
    arrow(ax, (cx, yx + R), (cx, yh - R), color=BLUE, lw=2.6, head=16)
    arrow(ax, (cx, yh + R), (cx, yy - R), color=PURPLE, lw=2.6, head=16)
    if wlabels:
        label(ax, cx - 0.42, (yx + yh) / 2, r"$W_x$", color=BLUE, size=BASE + 1, ha="right")
        label(ax, cx - 0.42, (yh + yy) / 2, r"$W_y$", color=PURPLE, size=BASE + 1, ha="right")


# ---- rolled ----
cx0 = 1.2
column(cx0, "t")
label(ax, cx0 - R - 0.12, yh, r"$h_t$", size=BASE + 3, ha="right")
loop = FancyArrowPatch((cx0 + R * 0.55, yh + R * 0.85), (cx0 + R * 0.55, yh - R * 0.85),
                       connectionstyle="arc3,rad=-1.6", arrowstyle="-|>", mutation_scale=16,
                       color=TERRA, lw=2.6, zorder=2)
ax.add_patch(loop)
label(ax, cx0 + 0.82, yh, r"$W_h$", color=TERRA, size=BASE + 1, ha="left")
label(ax, 3.05, yh, r"$\Longrightarrow$", color=GREY, size=BASE + 10)

# ---- unrolled ----
xs = [5.4, 7.35, 9.3, 11.25]
node(ax, 4.15, yh, 0.3, r"$h_0$", size=BASE + 2)
prev = 4.15 + 0.3
for k, cx in enumerate(xs, start=1):
    column(cx, str(k))
    arrow(ax, (prev, yh), (cx - R, yh), color=TERRA, lw=2.6, head=16)
    label(ax, (prev + cx - R) / 2, yh + 0.25, r"$W_h$", color=TERRA, size=BASE)
    label(ax, cx + R + 0.05, yh - R - 0.12, rf"$h_{k}$", size=BASE + 2, ha="left")
    prev = cx + R
arrow(ax, (prev, yh), (prev + 0.85, yh), color=TERRA, lw=2.6, head=16)

save(fig, "s5_rnn_unrolled")
