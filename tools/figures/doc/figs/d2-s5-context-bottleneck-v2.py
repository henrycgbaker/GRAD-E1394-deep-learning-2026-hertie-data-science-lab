"""d2-s5-context-bottleneck-v2 (Henry, 2026-11-26): d2-s5-context-bottleneck (imported, same numbers) with a new
frame 3 that comes with the slide's 'Bottleneck' click: both contexts c ringed in red, 'the bottleneck' beneath,
as in the last frame of d2-s5-seq2seq-run. Frames: 1 five tokens; 2 + fifty tokens; 3 + red boxes; 4 + plot;
5 + attention curve (the red boxes stay). Writes d2-s5-context-bottleneck-v2-1..5.png, .gif, .png (= frame 5)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyBboxPatch
from PIL import Image

spec = importlib.util.spec_from_file_location("cb", os.path.join(HERE, "d2-s5-context-bottleneck.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAME = "d2-s5-context-bottleneck-v2"
RING, RED = "#ef7f7a", "#b3302f"


def ring(c, xc):
    S = m.SCC
    c.ax.add_patch(FancyBboxPatch((xc - 2 * S - 14, m.YC - S / 2 - 14), 4 * S + 28, S + 28,
                                  boxstyle="round,pad=0,rounding_size=12", fc="none", ec=RING, lw=5, zorder=9))


def draw(k):
    base = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4}[k]
    c = m.draw(base)
    if k >= 3:
        for xc in (m.X5, m.X50):
            ring(c, xc)
            c.text(xc + 24, m.YC + m.SCC / 2 + 44, r"$\mathrm{the\ bottleneck}$", fs=22, color=RED, ha="left", z=10)
    return c


if __name__ == "__main__":
    frames = []
    for k in range(1, 6):
        c = draw(k)
        c.fig.savefig(f"{m.OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(m.png(c))
    draw(5).save(NAME, m.OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{m.OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2400, 2800, 2800, 2800, 5000],
              loop=0, optimize=True)
