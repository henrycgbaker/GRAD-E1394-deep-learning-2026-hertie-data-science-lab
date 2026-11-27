"""S5 · Fixed-window (lag) features. Hourly electricity load with hand-made lags at 1 h,
24 h and 168 h as extra columns: dependencies inside the window you chose (GOLD) are
captured; one from last winter, outside the window, is missed (RED, dashed).
Time axis not to scale."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}
fig, ax = canvas(10.4, 3.25)
y_ax = 1.0
x_left, x_now = 0.4, 9.6

# a schematic load series (grey, not to scale)
t = np.linspace(x_left, x_now, 900)
load = 1.75 + 0.12 * np.sin(2 * np.pi * (t - x_left) / 0.42) + 0.1 * np.sin(t * 0.9)
ax.plot(t, load, color=RULE, lw=1.4, zorder=1)

# time axis with hour ticks
arrow(ax, (x_left - 0.1, y_ax), (x_now + 0.45, y_ax), color=INK, lw=1.4, head=12)
for xt in np.arange(x_left, x_now, 0.16):
    line(ax, [xt, xt], [y_ax - 0.05, y_ax], color=GREY, lw=0.8)

# the window you choose in advance (GOLD)
wx0, wx1 = 5.9, 9.85
box(ax, (wx0 + wx1) / 2, 1.3, wx1 - wx0, 1.3, edge=GOLD, fill=tint(GOLD, 0.12),
    lw=2.2, radius=0.1, z=0)
label(ax, (wx0 + wx1) / 2, 2.2, "window, chosen in advance", color=GOLD, size=SMALL + 1)

lags = {r"$168$ h": 6.35, r"$24$ h": 8.2, r"$1$ h": 9.15}
for s, xl in lags.items():
    line(ax, [xl, xl], [y_ax, y_ax + 0.22], color=GOLD, lw=2.4, z=3)
    label(ax, xl, y_ax - 0.3, s, size=SMALL)

dot(ax, x_now, y_ax, color=INK, r=0.07, z=5)
label(ax, x_now, y_ax - 0.3, "now", size=SMALL + 1, **BOLD)
dot(ax, 1.4, y_ax, color=RED, r=0.07, z=5)
label(ax, 1.4, y_ax - 0.3, "last winter", size=SMALL)

# captured (inside the window) and missed (outside)
arrow(ax, (8.2, y_ax + 0.25), (x_now - 0.06, y_ax + 0.1), color=INK, lw=1.6, head=12,
      connection="arc3,rad=-0.45")
label(ax, 8.05, 1.55, "captured", size=SMALL + 1, ha="right")
arrow(ax, (1.4, y_ax + 0.1), (x_now + 0.02, y_ax + 0.12), color=RED, lw=1.6, head=12,
      ls=(0, (5, 3)), connection="angle3,angleA=60,angleB=160")
label(ax, 4.2, 2.66, "missed: outside the window", color=RED, size=SMALL + 1)

save(fig, "s5_fixed_window")
