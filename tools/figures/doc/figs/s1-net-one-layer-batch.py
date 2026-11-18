"""s1-net-one-layer-batch(-eq): the usual one-layer network figure (gen_net_layers / gen_one_layer style), fed a
batch: the WHOLE network is stacked NDEEP deep (one copy per observation: inputs, hidden units, weights, biases,
output), receding up-left and fading; arrows fade more slowly than the nodes.
  -batch      plain (at open)
  -batch-eq   + the batch equation X W(1) + b(1) = Z(1), g(Z(1)) = H(1) with shapes underbraced
Run from the folder holding gen_net_layers.py / nn_style.py:  python s1-net-one-layer-batch.py [outdir]"""
import os, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, PathPatch, FancyArrowPatch
from matplotlib.transforms import Affine2D
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.colors import to_hex
import gen_net_layers as g

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
BLUE, ACT, EDGE, MUTED = "#5f86a8", "#b3302f", "#111111", "#7a7a7a"
NDEEP, DX, DY, R = 5, 24, 20, 62


def mix(c1, c2, a):
    p = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    q = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * a):02x}" for x, y in zip(p, q))


def brace(ax, x0, x1, y, h=14, col="#555555", lw=1.8):
    xm = (x0 + x1) / 2; q = (x1 - x0) / 4
    verts = [(x0, y), (x0, y + h), (x0 + q, y + h), (xm - 6, y + h), (xm, y + h), (xm, y + 2 * h),
             (xm, y + h), (xm + 6, y + h), (x1 - q, y + h), (x1 - q, y + h), (x1, y + h), (x1, y)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, zorder=6))


def net(c, dx):
    g.draw_net(c, rows=[860, 520, 175], xs_rows=[[460, 760, 1060]] * 2 + [[760]],
               names=[r"$\mathbf{X}$", r"$\mathbf{H}^{(1)}$", r"$\hat{\mathbf{y}}$"],
               sizes=[None, None, None],
               labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (335, 690)),
                       (r"$\mathbf{w}^{(2)}$", r"$b^{(2)}$", (510, 330))],
               full=False, dx=dx, ftitle=r"$f(\mathbf{X})$", out_act="identity")


def ghost(c, depth, dx):
    """One receding copy of the whole network (another observation of the batch): same drawing, shifted
    up-left by depth steps, faded (arrows fade more slowly than nodes), no text, drawn behind the front copy."""
    t = depth / (NDEEP - 1)
    ax = c.ax
    before = set(ax.patches) | set(ax.lines) | set(ax.texts)
    net(c, dx)
    shift = Affine2D().translate(-DX * depth, -DY * depth) + ax.transData
    a_arrow, a_node = 0.30 + 0.40 * t, 0.40 + 0.45 * t
    for art in list(ax.patches) + list(ax.lines) + list(ax.texts):
        if art in before:
            continue
        if isinstance(art, Text):
            art.remove()
            continue
        art.set_transform(shift)
        art.set_zorder(0.2 * (NDEEP - 1 - depth) + 0.01 + 0.03 * art.get_zorder())   # above the layer box, below the front copy
        if isinstance(art, FancyArrowPatch):
            art.set_color(mix(to_hex(art.get_edgecolor()), "#ffffff", a_arrow))
            art.set_linewidth(art.get_linewidth() * (1 - 0.3 * t))
        elif isinstance(art, Line2D):
            col = to_hex(art.get_color())
            amt = a_arrow if art.get_marker() not in (None, "None", "") else a_node
            art.set_color(mix(col, "#ffffff", amt))
        else:
            art.set_edgecolor(mix(to_hex(art.get_edgecolor()), "#ffffff", a_node))
            art.set_linewidth(art.get_linewidth() * (1 - 0.3 * t))


def figure(eq):
    full = False
    W = g.W1[full]
    c = g.Canvas(W, 1260 if eq else 1000)
    dx = g.DX1[full]
    xs = [460 + dx, 760 + dx, 1060 + dx]
    y_in, y_h = 860, 520
    for depth in range(NDEEP - 1, 0, -1):             # the other observations: whole network copies, back first
        ghost(c, depth, dx)
    net(c, dx)
    x0, x1, y = 460 + dx - 95, 1060 + dx + 95, 520
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc="#c9a24f", ec="#c9a24f", alpha=0.16, lw=0, zorder=0))
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc="none", ec="#c9a24f", lw=3, ls=(0, (6, 4)), zorder=0))
    c.text(x1 + 20, y - 40, r"$\mathrm{one\ layer}$", fs=24, color="#a8842f", ha="left")
    c.text(x1 + 20, y + 2, r"$H_1\ \mathrm{neurons}$", fs=22, color="#a8842f", ha="left")
    c.text(70, y_in + 62, r"$n\ \mathrm{rows}$", fs=22, color=MUTED, ha="left")
    if not eq:
        c.save("s1-net-one-layer-batch", OUT)
        return
    rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
    pieces = [(r"$\mathbf{X}$", EDGE, r"n\times d"), (r"$\;\;\;\;$", EDGE, None),
              (r"$\mathbf{W}^{(1)}$", BLUE, r"d\times H_1"), (r"$\;\;+\;\;$", BLUE, None),
              (r"$\mathbf{b}^{(1)}$", BLUE, r"1\times H_1"), (r"$\;\;=\;\;$", EDGE, None),
              (r"$\mathbf{Z}^{(1)}$", EDGE, r"n\times H_1"), (r"$,\qquad$", EDGE, None),
              (r"$g(\mathbf{Z}^{(1)})$", ACT, None), (r"$\;\;=\;\;$", EDGE, None),
              (r"$\mathbf{H}^{(1)}$", EDGE, r"n\times H_1")]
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
    c.save("s1-net-one-layer-batch-eq", OUT)


for eq in (False, True):
    figure(eq)
print("wrote", OUT)
