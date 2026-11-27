"""S6 · The clock analogy for sinusoidal positions: three of the 'hands' (pairs of
dimensions, a sine and a cosine) at one position. Each hand turns a fixed step per
position; the fast hand repeats every 8 positions, the medium every 32, the slow every 128
(speeds picked for the picture). Dots trace the positions already passed.
One frame per position -> s6_pe_clock-0..N.png + s6_pe_clock.gif."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

POSITIONS = [0, 1, 2, 3, 4, 5, 8, 11, 16, 24, 32]
HANDS = [(1.9, 8, BLUE, "fast hand", "dims 1, 2"),
         (5.7, 32, TEAL, "medium hand", "dims 3, 4"),
         (9.5, 128, PURPLE, "slow hand", "dims 5, 6")]
R = 1.25


def frame(p):
    fig, ax = canvas(11.4, 4.9)
    cy = 2.35
    label(ax, 5.7, 4.6, f"position  {p}", size=BASE + 2, **BOLD)
    for cx, per, col, name, dims in HANDS:
        ax.add_patch(Circle((cx, cy), R, fc="none", ec=GREY, lw=1.4, zorder=1))
        line(ax, [cx, cx], [cy + R - 0.1, cy + R + 0.1], color=GREY, lw=1.4)
        for k in range(p + 1):
            a = 2 * np.pi * k / per
            dot(ax, cx + R * np.sin(a), cy + R * np.cos(a), color=tint(col, 0.45), r=0.055, z=2)
        a = 2 * np.pi * p / per
        ax.plot([cx, cx + (R - 0.2) * np.sin(a)], [cy, cy + (R - 0.2) * np.cos(a)], color=col,
                lw=3.4, solid_capstyle="round", zorder=4)
        dot(ax, cx, cy, color=col, r=0.08, z=5)
        label(ax, cx, cy + R + 0.4, name, size=BASE + 1)
        label(ax, cx, cy - R - 0.32, dims, color=GREY, size=SMALL + 1)
        label(ax, cx, cy - R - 0.64, f"one turn per {per} positions", color=GREY, size=SMALL)
    return fig


paths = [save(frame(p), f"s6_pe_clock-{k}") for k, p in enumerate(POSITIONS)]

from PIL import Image
frames = [Image.open(q).convert("RGB") for q in paths]
W0, H0 = max(f.width for f in frames), max(f.height for f in frames)
out = []
for f in frames:
    c = Image.new("RGB", (W0, H0), "white")
    c.paste(f, ((W0 - f.width) // 2, (H0 - f.height) // 2))
    out.append(c.resize((1500, round(H0 * 1500 / W0)), Image.LANCZOS))
gif = os.path.join(OUT, "s6_pe_clock.gif")
out[0].save(gif, save_all=True, append_images=out[1:], duration=1500, loop=0)
print(gif)
