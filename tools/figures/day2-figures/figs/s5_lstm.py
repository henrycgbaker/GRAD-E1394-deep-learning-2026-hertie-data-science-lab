"""S5 · LSTM cell, one step. The cell state c runs along the top (TERRA: the additive path
through time, the recurrent cousin of a residual connection) and is touched only by one
elementwise multiply (forget gate) and one add (input gate times candidate). The output
h is read out of c through tanh and the output gate. Gates (sigma) and the candidate
(tanh) are computed from [h_{t-1}, x_t]; their non-linearities are RED."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(9.8, 4.7)
yc, ym, yg, yb = 3.75, 2.65, 1.6, 0.75     # cell-state line, middle ops, gates, input bus
fx, ix, gx, ox, tx = 2.8, 4.2, 5.45, 6.7, 7.9
GW, GH, OR = 0.85, 0.46, 0.2


def op(cx, cy, sym):
    node(ax, cx, cy, OR, sym, lw=2.0, size=BASE + 1)


def gate(cx, cy, sym, name):
    box(ax, cx, cy, GW, GH, sym, edge=INK, lw=1.6, size=BASE + 2, text=RED)
    label(ax, cx, yb - 0.38, name, color=GREY, size=SMALL)


# cell boundary
box(ax, 5.3, 2.4, 7.0, 3.75, edge=RULE, fill=WHITE, lw=1.4, ls=(0, (5, 3)), radius=0.12, z=0)
label(ax, 8.65, 0.8, r"LSTM cell, step $t$", color=GREY, size=SMALL, ha="right")

# cell-state path (TERRA)
arrow(ax, (0.75, yc), (fx - OR, yc), color=TERRA, lw=2.8, head=1, style="-")
arrow(ax, (fx + OR, yc), (ix - OR, yc), color=TERRA, lw=2.8, head=1, style="-")
arrow(ax, (ix + OR, yc), (9.25, yc), color=TERRA, lw=2.8, head=16)
op(fx, yc, r"$\odot$")
op(ix, yc, r"$+$")
label(ax, 0.6, yc, r"$c_{t-1}$", size=BASE + 3, ha="right")
label(ax, 9.35, yc, r"$c_t$", size=BASE + 3, ha="left")

# input bus
line(ax, [1.0, ox], [yb, yb], color=GREY, lw=1.6)
label(ax, 0.9, yb, r"$[h_{t-1},\, x_t]$", size=BASE + 1, ha="right")
for x in (fx, ix, gx, ox):
    arrow(ax, (x, yb), (x, yg - GH / 2), color=GREY, lw=1.6, head=12)

gate(fx, yg, r"$\sigma$", r"forget $f$")
gate(ix, yg, r"$\sigma$", r"input $i$")
gate(gx, yg, r"$\tanh$", r"candidate $g$")
gate(ox, yg, r"$\sigma$", r"output $o$")

# forget gate scales the old cell state
arrow(ax, (fx, yg + GH / 2), (fx, yc - OR), color=GREY, lw=1.6, head=12)
# input gate x candidate, added to the cell state
op(ix, ym, r"$\odot$")
arrow(ax, (ix, yg + GH / 2), (ix, ym - OR), color=GREY, lw=1.6, head=12)
line(ax, [gx, gx], [yg + GH / 2, ym], color=GREY, lw=1.6)
arrow(ax, (gx, ym), (ix + OR, ym), color=GREY, lw=1.6, head=12)
arrow(ax, (ix, ym + OR), (ix, yc - OR), color=GREY, lw=1.6, head=12)

# read-out: tanh(c) x o -> h
box(ax, tx, ym, 0.75, 0.42, r"$\tanh$", edge=INK, lw=1.6, size=BASE, text=RED)
arrow(ax, (tx, yc), (tx, ym + 0.21), color=GREY, lw=1.6, head=12)
dot(ax, tx, yc, color=TERRA, r=0.06)
op(tx, yg, r"$\odot$")
arrow(ax, (tx, ym - 0.21), (tx, yg + OR), color=GREY, lw=1.6, head=12)
arrow(ax, (ox + GW / 2, yg), (tx - OR, yg), color=GREY, lw=1.6, head=12)
arrow(ax, (tx + OR, yg), (9.25, yg), color=INK, lw=1.8, head=14)
label(ax, 9.35, yg, r"$h_t$", size=BASE + 3, ha="left")

save(fig, "s5_lstm")
