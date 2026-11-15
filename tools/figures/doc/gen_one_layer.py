"""s1-net-one-layer(-simple): the single-hidden-layer network with the hidden row boxed as 'one layer: H neurons'."""
import sys
from matplotlib.patches import FancyBboxPatch
import gen_net_layers as g
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
for full in (False,):
    c = g.Canvas(g.W1[full], 1000)
    g.single(c, full=full)
    dx = g.DX1[full]
    x0, x1, y = 460 + dx - 95, 1060 + dx + 95, 520
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc="#c9a24f", ec="#c9a24f", alpha=0.16, lw=0, zorder=0))
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc="none", ec="#c9a24f", lw=3, ls=(0, (6, 4)), zorder=0))
    c.text(x1 + 20, y - 40, r"$\mathrm{one\ layer}$", fs=24, color="#a8842f", ha="left")
    c.text(x1 + 20, y + 2, r"$H_1\ \mathrm{neurons}$", fs=22, color="#a8842f", ha="left")
    c.save("s1-net-one-layer" + g.SUF[full], OUT)
