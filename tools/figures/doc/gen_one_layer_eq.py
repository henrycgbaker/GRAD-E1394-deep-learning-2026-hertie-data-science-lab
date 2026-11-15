"""s1-net-one-layer-eq: the one-layer (boxed hidden row) figure with the layer's equation underneath,
x W + b = z,  g(z) = h, with shapes as underbraces (as in the one-neuron figure)."""
import sys
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, PathPatch
import gen_net_layers as g
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
BLUE, ACT, EDGE, MUTED = "#5f86a8", "#b3302f", "#111111", "#7a7a7a"

def brace(ax, x0, x1, y, h=14, col="#555555", lw=1.8):
    xm = (x0 + x1) / 2; q = (x1 - x0) / 4
    verts = [(x0, y), (x0, y + h), (x0 + q, y + h), (xm - 6, y + h), (xm, y + h), (xm, y + 2 * h),
             (xm, y + h), (xm + 6, y + h), (x1 - q, y + h), (x1 - q, y + h), (x1, y + h), (x1, y)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, zorder=6))

full = False
W = g.W1[full]
c = g.Canvas(W, 1260)
g.single(c, full=full)
dx = g.DX1[full]
x0, x1, y = 460 + dx - 95, 1060 + dx + 95, 520
c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                              fc="#c9a24f", ec="#c9a24f", alpha=0.16, lw=0, zorder=0))
c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                              fc="none", ec="#c9a24f", lw=3, ls=(0, (6, 4)), zorder=0))
c.text(x1 + 20, y - 40, r"$\mathrm{one\ layer}$", fs=24, color="#a8842f", ha="left")
c.text(x1 + 20, y + 2, r"$H_1\ \mathrm{neurons}$", fs=22, color="#a8842f", ha="left")
# the same picture without the equation (same canvas, so a click can swap one for the other)
c.fig.savefig(f"{OUT}/s1-net-one-layer-noeq.png", dpi=250, facecolor="white")
# the layer's equation with shapes underbraced
rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
pieces = [(r"$\mathbf{x}$", EDGE, r"1\times d"), (r"$\;\;\;\;$", EDGE, None), (r"$\mathbf{W}^{(1)}$", BLUE, r"d\times H_1"),
          (r"$\;\;+\;\;$", BLUE, None), (r"$\mathbf{b}^{(1)}$", BLUE, r"1\times H_1"), (r"$\;\;=\;\;$", EDGE, None),
          (r"$\mathbf{z}^{(1)}$", EDGE, r"1\times H_1"), (r"$,\qquad$", EDGE, None), (r"$g(\mathbf{z}^{(1)})$", ACT, None),
          (r"$\;\;=\;\;$", EDGE, None), (r"$\mathbf{h}^{(1)}$", EDGE, r"1\times H_1")]
yq = 1110; xx = 0; ts = []
for s_, col, dim in pieces:
    t = c.ax.text(xx, yq, s_, fontsize=27, color=col, ha="left", va="baseline", zorder=7)
    bb = t.get_window_extent(rend); (a0, _), (a1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
    ts.append((t, dim, a0, a1)); xx = a1
shift = W / 2 - xx / 2
for t, dim, a0, a1 in ts:
    px, py = t.get_position(); t.set_position((px + shift, py))
    if dim:
        xm = (a0 + a1) / 2 + shift; half = 40
        brace(c.ax, xm - half, xm + half, yq + 20, h=14)
        c.text(xm, yq + 80, rf"${dim}$", fs=20, color=MUTED)
c.save("s1-net-one-layer-eq", OUT)
