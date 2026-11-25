"""S5 · GRU cell, one step. One state h (TERRA, the additive path through time) is both
memory and output: the update gate z blends the old h with a candidate,
h_t = (1 - z) * h_{t-1} + z * candidate, and the reset gate r decides how much of the
old h the candidate sees. Drawn to match the LSTM figure (same layout and colours)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(9.8, 4.7)
yc, ym, yg, yb = 3.75, 2.65, 1.6, 0.75
zx, rx, mx, cx = 2.8, 4.2, 5.35, 6.6
GW, GH, OR = 0.85, 0.46, 0.2


def op(x, y, sym):
    node(ax, x, y, OR, sym, lw=2.0, size=BASE + 1)


def gate(x, y, sym, name):
    box(ax, x, y, GW, GH, sym, edge=INK, lw=1.6, size=BASE + 2, text=RED)
    label(ax, x, yb - 0.38, name, color=GREY, size=SMALL)


box(ax, 5.3, 2.4, 7.0, 3.75, edge=RULE, fill=WHITE, lw=1.4, ls=(0, (5, 3)), radius=0.12, z=0)
label(ax, 8.65, 0.8, r"GRU cell, step $t$", color=GREY, size=SMALL, ha="right")

# state path (TERRA)
arrow(ax, (0.75, yc), (zx - OR, yc), color=TERRA, lw=2.8, style="-")
arrow(ax, (zx + OR, yc), (cx - OR, yc), color=TERRA, lw=2.8, style="-")
arrow(ax, (cx + OR, yc), (9.25, yc), color=TERRA, lw=2.8, head=16)
op(zx, yc, r"$\odot$")
op(cx, yc, r"$+$")
label(ax, 0.6, yc, r"$h_{t-1}$", size=BASE + 3, ha="right")
label(ax, 9.35, yc, r"$h_t$", size=BASE + 3, ha="left")

# input bus
line(ax, [1.0, cx], [yb, yb], color=GREY, lw=1.6)
label(ax, 0.9, yb, r"$[h_{t-1},\, x_t]$", size=BASE + 1, ha="right")
for x in (zx, rx):
    arrow(ax, (x, yb), (x, yg - GH / 2), color=GREY, lw=1.6, head=12)
arrow(ax, (mx, yb), (mx, yg - OR), color=GREY, lw=1.6, head=12)
label(ax, mx + 0.1, (yb + yg) / 2 - 0.05, r"$h_{t-1}$", color=GREY, size=SMALL, ha="left")
arrow(ax, (cx, yb), (cx, yg - GH / 2), color=GREY, lw=1.6, head=12)
label(ax, cx + 0.1, (yb + yg) / 2 - 0.12, r"$x_t$", color=GREY, size=SMALL, ha="left")

gate(zx, yg, r"$\sigma$", r"update $z$")
gate(rx, yg, r"$\sigma$", r"reset $r$")
gate(cx, yg, r"$\tanh$", "candidate")

# reset gate scales the old state the candidate sees
op(mx, yg, r"$\odot$")
arrow(ax, (rx + GW / 2, yg), (mx - OR, yg), color=GREY, lw=1.6, head=12)
arrow(ax, (mx + OR, yg), (cx - GW / 2, yg), color=GREY, lw=1.6, head=12)

# update gate: (1 - z) keeps the old state, z lets the candidate in
arrow(ax, (zx, yg + GH / 2), (zx, yc - OR), color=GREY, lw=1.6, head=12)
label(ax, zx + 0.1, 3.25, r"$1 - z$", color=GREY, size=SMALL, ha="left")
dot(ax, zx, ym, color=GREY, r=0.045)
op(cx, ym, r"$\odot$")
arrow(ax, (zx, ym), (cx - OR, ym), color=GREY, lw=1.6, head=12)
label(ax, (zx + cx) / 2, ym + 0.17, r"$z$", color=GREY, size=SMALL)
arrow(ax, (cx, yg + GH / 2), (cx, ym - OR), color=GREY, lw=1.6, head=12)
arrow(ax, (cx, ym + OR), (cx, yc - OR), color=GREY, lw=1.6, head=12)

save(fig, "s5_gru")
