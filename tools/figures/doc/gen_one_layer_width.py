"""s1-net-layer-narrow / -wide: the one-layer figure with a concrete d = 4 inputs and a hidden layer that is
narrower (H = 2) or wider (H = 7) than its input; same house style and boxed hidden row as s1-net-one-layer."""
import sys
from matplotlib.patches import FancyBboxPatch
import gen_net_layers as g
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
CX, W = 1000, 2000
GOLD, GOLDT = "#c9a24f", "#a8842f"

def fig(H, name, tag1, tag2):
    c = g.Canvas(W, 1000)
    xin = [CX + (k - 1.5) * 230 for k in range(4)]
    sp = 300 if H <= 3 else 165
    xh = [CX + (k - (H - 1) / 2) * sp for k in range(H)]
    g.draw_net(c, rows=[860, 520, 175], xs_rows=[xin, xh, [CX]],
               names=[r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\hat{y}$"], sizes=[""] * 3,
               labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (min(xin[0], xh[0]) - 150, 690)),
                       (r"$\mathbf{w}^{(2)}$", r"$b^{(2)}$", (min(xh[0], CX) - 60 if H > 3 else CX - 260, 330))],
               full=False, ftitle=r"$f(\mathbf{x})$", out_act="identity")
    for k, x in enumerate(xin):
        c.text(x, 860, rf"$x_{k + 1}$", fs=34)
    x0, x1, y = xh[0] - 95, xh[-1] + 95, 520
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc=GOLD, ec=GOLD, alpha=0.16, lw=0, zorder=0))
    c.ax.add_patch(FancyBboxPatch((x0, y - 90), x1 - x0, 180, boxstyle="round,pad=6,rounding_size=30",
                                  fc="none", ec=GOLD, lw=3, ls=(0, (6, 4)), zorder=0))
    c.text(x1 + 30, y - 40, tag1, fs=24, color=GOLDT, ha="left")
    c.text(x1 + 30, y + 2, tag2, fs=22, color=GOLDT, ha="left")
    c.save(name, OUT)

fig(2, "s1-net-layer-narrow", r"$\mathrm{narrower}$", r"$H_1 = 2 < d = 4$")
fig(7, "s1-net-layer-wide", r"$\mathrm{wider}$", r"$H_1 = 7 > d = 4$")
