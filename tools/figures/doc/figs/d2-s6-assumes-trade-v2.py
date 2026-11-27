"""S6/S7 (Henry, 2026-11-27: "make it look more professional / elegant"): the trade balance, v2 of d2-s6-assumes-trade.
Same content and the same two frames (1: what attention buys alone, beam tipped; 2: + what it costs, nearly level),
redrawn in a lighter, cleaner hand:
  a slim beam with a small triangular fulcrum on a thin post and a short base (no grey wedge);
  each pan a shallow dish hung plumb from the beam end on one fine rod (hidden behind the weights);
  the items stacked in the pan as even weights: same size, same font size, thin tinted outline (plum buys, terracotta
  costs), centred in their pan; the pan titles small and coloured above the hooks.
(Henry, 2026-11-27: "add new frame: nothing in either basket: evenly balanced"): a new first frame, both pans empty,
the beam level, both titles grey; the old frames 1, 2 are now 2, 3.
Writes d2-s6-assumes-trade-v2-1..3.png, d2-s6-assumes-trade-v2.png (= frame 3) and d2-s6-assumes-trade-v2.gif."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Arc
from d2_common import PLUM, TERRA, tint
from d2_s5_attn_common import Anim, W

WD, HT = 2200, 900
PX, PY = 1100, 250             # pivot
L = 700                        # half beam
INKL = "#3a3a3a"
STR = "#a8a8a8"
BUYS = [W("one hop, any two words"), W("a contextual representation per word"), W("fully parallel")]
COSTS = [r"$n \times n$" + W(" scores:") + r" $n^2$", W("no sense of order")]
BW, BHT, GAP = 680, 58, 12     # weight width, height, gap
DROP = 360                     # hook to pan floor


def weight(c, x, y, label, col, z=6):
    c.ax.add_patch(FancyBboxPatch((x - BW / 2, y - BHT / 2), BW, BHT, boxstyle="round,pad=0,rounding_size=10",
                                  fc=tint(col, 0.10), ec=tint(col, 0.75), lw=1.8, zorder=z))
    c.text(x, y, label, fs=17.5, color="#222222", z=z + 2)


def pan(c, x, y, items, col, title, on):
    """Hook at (x, y) on the beam; strings to the rim; a shallow bowl; items stacked from the floor up."""
    floor = y + DROP
    rim = floor - 20
    c.ax.plot([x, x], [y + 6, rim], color=STR, lw=1.6, zorder=2)          # one plumb rod, hidden by the weights
    c.ax.add_patch(Arc((x, rim), BW + 40, 40, theta1=0, theta2=180, color=INKL, lw=3.2, zorder=3))  # y down: bowl
    c.ax.add_patch(Circle((x, y), 7, fc="white", ec=INKL, lw=2.4, zorder=5))
    c.text(x, y - 46, title, fs=26, color=col if on else "#c8c8c8")
    for k, lab in enumerate(reversed(items)):
        weight(c, x, rim - BHT / 2 - 6 - k * (BHT + GAP), lab, col)


def balance(c, costs, buys=True):
    ang = np.deg2rad(0 if not buys else (-7 if not costs else -2))          # negative: left side down (y grows downward)
    dx, dy = L * np.cos(ang), -L * np.sin(ang)
    lx, ly, rx, ry = PX - dx, PY + dy, PX + dx, PY - dy
    # post, fulcrum, base
    c.ax.plot([PX, PX], [PY + 40, 830], color=INKL, lw=3, solid_capstyle="round", zorder=1)
    c.ax.add_patch(Polygon([(PX, PY + 4), (PX - 26, PY + 44), (PX + 26, PY + 44)], closed=True, fc=INKL, ec=INKL,
                           lw=1, zorder=2))
    c.ax.plot([PX - 150, PX + 150], [832, 832], color=INKL, lw=4, solid_capstyle="round", zorder=1)
    # beam
    c.ax.plot([lx, rx], [ly, ry], color=INKL, lw=5, solid_capstyle="round", zorder=3)
    c.ax.add_patch(Circle((PX, PY), 9, fc="white", ec=INKL, lw=2.6, zorder=4))
    pan(c, lx, ly, BUYS if buys else [], PLUM, W("what it buys"), buys)
    pan(c, rx, ry, COSTS if costs else [], TERRA, W("what it costs"), costs)


if __name__ == "__main__":
    an = Anim("d2-s6-assumes-trade-v2", WD, HT)
    an.add(lambda c: balance(c, False, buys=False), 2200)
    an.add(lambda c: balance(c, False), 2800)
    an.add(lambda c: balance(c, True), 4500)
    an.write_gif()
    an.static(lambda c: balance(c, True))
    print("assumes-trade v2: 3 frames")
