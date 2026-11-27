"""d2-s5-static-context-v2 (Henry, 2026-11-26): d2-s5-static-context (imported, same figure) with the bottleneck
box of d2-s5-seq2seq-run / d2-s5-context-bottleneck-v2 on both frames: the context c ringed in red, 'fixed
values' beneath; in frame 2 every copy of c beside the inputs gets the same red box. Writes d2-s5-static-context-v2-1..2.png, .gif, .png (= frame 2)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyBboxPatch
from PIL import Image

spec = importlib.util.spec_from_file_location("sc", os.path.join(HERE, "d2-s5-static-context.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAME = "d2-s5-static-context-v2"
RING, RED = "#ef7f7a", "#b3302f"


def frame(k):
    c = m.frame(k)
    S = m.SC * 1.25
    c.ax.add_patch(FancyBboxPatch((m.XC - 2 * S - 10, m.YS - S / 2 - 10), 4 * S + 20, S + 20,
                                  boxstyle="round,pad=0,rounding_size=10", fc="none", ec=RING, lw=5, zorder=9))
    c.text(m.XC + 50, m.YS + S / 2 + 42, r"$\mathrm{fixed\ values}$", fs=22, color=RED, z=10)
    if k == 2:                                  # the same red box on every copy of c beside the inputs
        s = m.SC * 0.6
        for t in range(m.N):
            x = m.XS[t] + 92
            y = m.Y_IN - 105
            c.ax.add_patch(FancyBboxPatch((x - 2 * s - 6, y - s / 2 - 6), 4 * s + 12, s + 12,
                                          boxstyle="round,pad=0,rounding_size=6", fc="none", ec=RING, lw=3.2,
                                          zorder=9))
    return c


if __name__ == "__main__":
    frames = []
    for k in (1, 2):
        cv = frame(k)
        cv.fig.savefig(f"{m.OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(m.png(cv))
    frame(2).save(NAME, m.OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{m.OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600, 4200], loop=0, optimize=True)
