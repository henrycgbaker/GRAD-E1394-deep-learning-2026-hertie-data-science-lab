"""s1-mlp-panel: the whole two-hidden-layer network on one slide, with concrete widths d=5 -> 8 -> 6 -> K=4.
Left: each layer's equation on one line (vectors black, W and b in the layer colour, the activation red).
Middle: the network, every unit drawn (so the widths are visible). Right: the same layer as matrices,
row-aligned: the activation vector on each row, and W, b side by side between the rows, with a pale dashed
arrow carrying g's output up to become the next layer's input.
Run: python s1-mlp-panel.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
from nn_style import Canvas, MUTED, EDGE
from gen_net_layers import LAYER, tint, ACT, draw_net

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
WID = [5, 8, 6, 4]
ROWS = [1250, 900, 550, 200]
SP = 165
CX = 1130                                    # centre of the network
c = Canvas(3550, 1400)


def xs(n):
    return [CX + (k - (n - 1) / 2) * SP for k in range(n)]


names = [r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{h}^{(2)}$", r"$\hat{\mathbf{y}}$"]
xr = [xs(n) for n in WID]
draw_net(c, rows=ROWS, xs_rows=xr, names=names, sizes=[""] * 4,
         labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (xr[1][0] - 150, (ROWS[0] + ROWS[1]) / 2)),
                 (r"$\mathbf{W}^{(2)}$", r"$\mathbf{b}^{(2)}$", (xr[1][0] - 150, (ROWS[1] + ROWS[2]) / 2)),
                 (r"$\mathbf{W}^{(3)}$", r"$\mathbf{b}^{(3)}$", (xr[2][0] - 150, (ROWS[2] + ROWS[3]) / 2))],
         full=False, ftitle=r"$\mathbf{f}(\mathbf{x})$", out_act="exp")
for k, x in enumerate(xr[0]):
    c.text(x, ROWS[0], rf"$x_{k + 1}$", fs=34)

# ---- left: one-line equation per layer, under the row name
rend = c.fig.canvas.get_renderer()
inv = c.ax.transData.inverted()


def seq(x, y, pieces, fs=21):
    for s_, colr in pieces:
        t = c.ax.text(x, y, s_, fontsize=fs, color=colr, ha="left", va="baseline", zorder=7)
        x = inv.transform((t.get_window_extent(rend).x1, 0))[0]


eqs = [(r"$\mathbf{h}^{(1)}$", r"$g($", r"$\mathbf{x}$", 1, r"$)$"),
       (r"$\mathbf{h}^{(2)}$", r"$g($", r"$\mathbf{h}^{(1)}$", 2, r"$)$"),
       (r"$\hat{\mathbf{y}}$", r"$\mathrm{softmax}($", r"$\mathbf{h}^{(2)}$", 3, r"$)$")]
for l, (lhs, fn, inp, k, close) in enumerate(eqs):
    seq(70, ROWS[l + 1] + 80, [(lhs + r"$\ =\ $", EDGE), (fn, ACT), (inp + r"$\,$", EDGE),
                               (rf"$\mathbf{{W}}^{{({k})}} + \mathbf{{b}}^{{({k})}}$", LAYER[l]), (close, ACT)])
c.text(70, ROWS[-1] - 120, r"$\mathit{Each\ layer,\ one\ line}$", fs=17, ha="left", color=MUTED)

# ---- right: the same network as matrices
XV = 2330                                     # centre of the activation vectors
S, SM = 40, 26
shp = [rf"$1\times {n}$" for n in WID]
for n, y, sh in zip(WID, ROWS, shp):
    x0 = XV - n * S / 2
    for j in range(n):
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc="#eeeeee", ec="#777777", lw=1.6, zorder=3))
    c.text(XV, y + 52, sh, fs=22, color=MUTED)
c.text(XV, ROWS[-1] - 120, r"$\mathit{As\ matrices}$", fs=17, color=MUTED)
for l in range(3):
    y0, y1 = ROWS[l], ROWS[l + 1]
    ym = (y0 + y1) / 2
    n_in, n_out = WID[l], WID[l + 1]
    c.ax.add_patch(FancyArrowPatch((XV, y0 - S / 2 - 40), (XV, y1 + S / 2 + 62), arrowstyle="-|>",
                                   mutation_scale=24, lw=3.2, color=LAYER[l], zorder=2))
    xw = XV + 210
    c.text(xw - 40, ym, r"$\times$", fs=28, color="#555555")
    for i in range(n_in):
        for j in range(n_out):
            c.ax.add_patch(Rectangle((xw + j * SM, ym - n_in * SM / 2 + i * SM), SM, SM, fc=tint(LAYER[l], 0.28),
                                     ec="#8a8a8a", lw=1.3, zorder=3))
    c.text(xw + n_out * SM / 2, ym - n_in * SM / 2 - 30, rf"$\mathbf{{W}}^{{({l + 1})}}$", fs=26, color=LAYER[l])
    c.text(xw + n_out * SM / 2, ym + n_in * SM / 2 + 26, rf"${n_in}\times {n_out}$", fs=20, color=MUTED)
    xb = xw + n_out * SM + 80
    c.text(xb - 40, ym, r"$+$", fs=28, color="#555555")
    for j in range(n_out):
        c.ax.add_patch(Rectangle((xb + j * SM, ym - SM / 2), SM, SM, fc=tint(LAYER[l], 0.28), ec="#8a8a8a", lw=1.3,
                                 zorder=3))
    c.text(xb + n_out * SM / 2, ym - 42, rf"$\mathbf{{b}}^{{({l + 1})}}$", fs=26, color=LAYER[l])
    c.text(xb + n_out * SM / 2, ym + 42, rf"$1\times {n_out}$", fs=20, color=MUTED)
    xg = xb + n_out * SM + 40
    c.text(xg, ym, r"$\rightarrow$", fs=28, color="#555555", ha="left")
    act = r"$g(\cdot)$" if l < 2 else r"$\mathrm{softmax}(\cdot)$"
    c.text(xg + 70, ym, act, fs=28, color=ACT, ha="left")
    xc = xg + 70 + (42 if l < 2 else 125)
    xe = XV + WID[l + 1] * S / 2 + 18
    c.ax.plot([xc, xc], [ym - 32, y1], color="#c4c4c4", lw=2.2, ls=(0, (5, 4)), zorder=1)
    c.ax.add_patch(FancyArrowPatch((xc, y1), (xe, y1), arrowstyle="-|>", mutation_scale=20, lw=2.2,
                                   color="#c4c4c4", ls=(0, (5, 4)), zorder=1))
c.save("s1-mlp-panel", OUT)
print("wrote", OUT)
