"""d2-s5-streaming-state-v2 (Henry, 2026-11-26): as d2-s5-streaming-state (imported, every number computed there), but
the state h_t shows its values: stronger greyscale shading (g = 0.70 - 0.34 v on the fixed -1..1 scale, so the change
from step to step is visible) and each cell's number written in it.
Writes d2-s5-streaming-state-v2-1..7 (+ .gif, .png) and d2-s5-streaming-state-v2-alt-1..3 (+ .gif, .png)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle

spec = importlib.util.spec_from_file_location("ss", os.path.join(HERE, "d2-s5-streaming-state.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)                     # only computes; drawing runs under its __main__

NAME = "d2-s5-streaming-state-v2"


def state_strip(c, x0, y, h, S=ss.SQ, hl=True):
    h = np.clip(np.asarray(h, float), -1, 1)
    for j, v in enumerate(h):
        g = min(0.97, 0.70 - 0.34 * v)
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=(g, g, g), ec="#8c8c8c", lw=1.6, zorder=3))
        c.text(x0 + (j + .5) * S, y, rf"${v:.2f}$", fs=S * 0.17,
               color="white" if g < 0.55 else ss.INK, z=7)
    c.ax.add_patch(Rectangle((x0, y - S / 2), 4 * S, S, fc="none", ec=ss.INK if hl else "#9a9a9a",
                             lw=4.2 if hl else 1.9, zorder=5))
    return x0 + 2 * S


ss.state_strip = state_strip

if __name__ == "__main__":
    frames = [ss.snap(ss.draw(k), f"{NAME}-{k}") for k in range(1, len(ss.TS) + 1)]
    ss.draw(len(ss.TS)).save(NAME, ss.OUT)
    ss.write_gif(frames, [1600] * (len(ss.TS) - 1) + [4500], f"{NAME}.gif")
    fa = [ss.snap(ss.draw_alt(k), f"{NAME}-alt-{k}") for k in (1, 2, 3)]
    ss.draw_alt(3).save(f"{NAME}-alt", ss.OUT)
    ss.write_gif(fa, [2600, 2600, 4500], f"{NAME}-alt.gif")
