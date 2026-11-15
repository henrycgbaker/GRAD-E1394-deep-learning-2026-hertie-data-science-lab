"""
  s1-neuron           one artificial neuron in the standard NN style (weights/bias in the layer-1 blue)
  s1-linsep           OR / AND(not x1, x2) / AND(x1, not x2): recreation of the companion-notes figure
  s1-xor              XOR in input space vs hidden space, same aesthetic as s1-linsep
Run:  python gen_neuron_xor.py [outdir]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
from nn_style import Canvas, ARROW, MUTED, BLUE, TEAL, TERRA

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
SANS = "DejaVu Sans"


# ------------------------------------------------------------------ one neuron
ACT = "#b3302f"
EDGE = "#111111"
PALE = "#9fb6ca"          # pale layer-1 blue for the operation marks


def seq(c, x, y, pieces, fs=26, ha="left"):
    """Write [(mathtext, colour), ...] side by side starting at x (ha='center': centred on x)."""
    rend = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    ts, x0 = [], x
    for s_, colr in pieces:
        t = c.ax.text(x0, y, s_, fontsize=fs, color=colr, ha="left", va="baseline", zorder=7)
        x0 = inv.transform((t.get_window_extent(rend).x1, 0))[0]
        ts.append(t)
    if ha == "center":
        shift = (x0 - x) / 2
        for t in ts:
            px, py = t.get_position()
            t.set_position((px - shift, py))


def neuron(full=False):
    """One artificial neuron: inputs -> weighted sum (z) -> activation g (red) -> h.
    full=True adds the two formulas (only g in red; w, b in the layer-1 blue) and every shape (z's in red)."""
    c = Canvas(1500, 1000 if full else 880)
    R = 62
    xs = [(140, 140), (140, 380), (140, 620)]
    S, G, Hn = (640, 380), (980, 380), (1330, 380)
    for p in xs:
        c.arrow(p, S, R, 78, color=BLUE, lw=3.6, head=26)
    for k, (p, dy) in enumerate(zip(xs, (-58, -42, 30))):
        m = (np.array(p) + np.array(S)) / 2
        c.text(m[0] + 10, m[1] + dy, [r"$w_1$", r"$w_j$", r"$w_d$"][k], fs=34, color=BLUE)
        c.text(m[0] - 48, m[1] + dy + 2, r"$\times$", fs=24, color=PALE)        # each input is multiplied by its weight
    for ya, yb in ((140, 380), (380, 620)):
        c.text(140, (ya + yb) / 2, r"$\vdots$", fs=30, color="#555555")
    b0 = (640, 640)                                   # bias stub, as in the network figures
    c.arrow(b0, S, 0, 78, color=BLUE, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
    c.text(640, 700, r"$b$", fs=36, color=BLUE)
    c.text(596, 702, r"$+$", fs=26, color=PALE)                                  # ... and the bias is added
    c.arrow(S, G, 78, R, lw=3.6, head=26)
    c.text((S[0] + G[0]) / 2, 330, r"$z$", fs=36)
    c.arrow(G, Hn, R, R, lw=3.6, head=26)
    for k, p in enumerate(xs):
        c.node(p, R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][k], fs=38)
    c.node(S, 78, label=r"$\Sigma$", fs=44)
    c.node(G, R, icon="sigmoid", icon_color=ACT)
    c.text(G[0], G[1] + 100, r"$g(\cdot)$", fs=32, color=ACT)
    c.node(Hn, R, label=r"$h$", fs=40)
    c.text(140, 745, r"$\mathrm{inputs}$", fs=26, color=MUTED)
    c.text(1330, 480, r"$\mathrm{output}$", fs=26, color=MUTED)
    if full:
        f = 20                                         # shapes, small, next to what they describe
        c.text(140, 790, r"$\mathbf{x}\!:\ 1 \times d$", fs=f, color=EDGE)
        c.text(420, 595, r"$\mathbf{w}\!:\ d \times 1$", fs=f, color=BLUE)
        c.text(640, 745, r"$b\!:\ 1 \times 1$", fs=f, color=BLUE)
        c.text((S[0] + G[0]) / 2, 285, r"$z\!:\ 1 \times 1$", fs=f, color=EDGE)
        c.text(1330, 525, r"$h\!:\ 1 \times 1$", fs=f, color=EDGE)

    # both formulas on one row (vectors black, w and b blue, the activation g(z) red)
    seq(c, 750, 940 if full else 815, [(r"$z\,=\,\mathbf{x}$", EDGE), (r"$\mathbf{w}\,+\,b,$", BLUE),
                                        (r"$\qquad h\,=\,$", EDGE), (r"$g(z)$", ACT)], fs=34, ha="center")
    c.save("s1-neuron" + ("" if full else "-simple"), OUT)


# ------------------------------------------------------------------ shared logic-plot style
def logic_axes(ax, title, xlabel=r"$x_1$", ylabel=r"$x_2$", ticks=((0, 1), (0, 1)), lims=((-0.75, 1.75), (-0.6, 1.75))):
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
    ax.set_aspect("equal")
    ax.axis("off")
    x0, y0 = lims[0][0], lims[1][0]
    kw = dict(arrowstyle="-|>", mutation_scale=34, lw=4.2, color="black", shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(lims[0][1], y0), xytext=(x0, y0), arrowprops=kw)
    ax.annotate("", xy=(x0, lims[1][1]), xytext=(x0, y0), arrowprops=kw)
    for t in ticks[0]:
        ax.text(t, y0 - 0.22, f"{t:g}", ha="center", va="center", fontsize=24, family=SANS)
    for t in ticks[1]:
        ax.text(x0 - 0.15, t, f"{t:g}", ha="center", va="center", fontsize=24, family=SANS)
    ax.text((x0 + lims[0][1]) / 2, y0 - 0.5, xlabel, ha="center", va="center", fontsize=34)
    ax.text(x0 - 0.42, (y0 + lims[1][1]) / 2, ylabel, ha="center", va="center", fontsize=34, rotation=90)
    ax.set_title(title, fontsize=34, pad=6)


CLS_COL = {0: BLUE, 1: "#b3302f"}        # class 0: blue circle, class 1: red triangle


def mark(ax, x, y, cls):
    m = "^" if cls else "o"
    ax.plot([x], [y], m, ms=22, mfc="white", mec=CLS_COL[cls], mew=4.5, zorder=5)


def key(fig, y=0.035):
    """Class key centred under the figure."""
    for x, cls, lab in ((0.42, 0, r"$\mathrm{class}\ 0$"), (0.56, 1, r"$\mathrm{class}\ 1$")):
        fig.lines.append(matplotlib.lines.Line2D([x], [y + 0.012], marker="^" if cls else "o", ms=18, mfc="white",
                                                 mec=CLS_COL[cls], mew=4, transform=fig.transFigure))
        fig.text(x + 0.018, y + 0.012, lab, fontsize=26, va="center")


def dashed(ax, p, q, col="black"):
    ax.plot([p[0], q[0]], [p[1], q[1]], ls=(0, (6, 4)), lw=3.4, color=col, zorder=2)


def linsep():
    fig, axs = plt.subplots(1, 3, figsize=(15.8, 6.9), dpi=150)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.24, top=0.89, wspace=0.35)
    pts = [(0, 0), (0, 1), (1, 0), (1, 1)]
    specs = [(r"$\mathrm{OR}\,(x_1, x_2)$", lambda a, b: a or b, ((-0.5, 1.0), (1.0, -0.5))),
             (r"$\mathrm{AND}\,(\overline{x_1}, x_2)$", lambda a, b: (not a) and b, ((-0.55, -0.15), (0.9, 1.35))),
             (r"$\mathrm{AND}\,(x_1, \overline{x_2})$", lambda a, b: a and (not b), ((0.05, -0.5), (1.5, 0.95)))]
    for ax, (t, f, line) in zip(axs, specs):
        logic_axes(ax, t)
        dashed(ax, *line)
        for a, b in pts:
            mark(ax, a, b, int(bool(f(a, b))))
    key(fig)
    fig.savefig(f"{OUT}/s1-linsep.svg", facecolor="white")
    fig.savefig(f"{OUT}/s1-linsep.png", dpi=250, facecolor="white")
    plt.close(fig)


def xor():
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.6), dpi=150, gridspec_kw=dict(width_ratios=[2.5, 3.2]))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.26, top=0.9, wspace=0.18)
    # input space: XOR, two candidate lines that both fail
    ax = axs[0]
    logic_axes(ax, r"$\mathrm{input\ space}$")
    dashed(ax, (-0.6, 0.95), (0.95, -0.6), "#9a9a9a")
    dashed(ax, (0.05, 1.7), (1.7, 0.05), "#9a9a9a")
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        mark(ax, a, b, a ^ b)
    # hidden space: h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1)
    ax = axs[1]
    logic_axes(ax, r"$\mathrm{hidden\ space}$", xlabel=r"$h_1$", ylabel=r"$h_2$", ticks=((0, 1, 2), (0, 1)),
               lims=((-0.6, 2.6), (-0.6, 1.75)))
    xx = np.array([-0.45, 2.55])
    ax.plot(xx, (xx - 0.5) / 2, lw=4.2, color=TEAL, zorder=3)          # h1 - 2 h2 = 0.5
    ax.text(2.55, 1.32, r"$h_1 - 2h_2 = 0.5$", fontsize=28, color=TEAL, ha="right")
    mark(ax, 0, 0, 0); mark(ax, 2, 1, 0); mark(ax, 1, 0, 1)
    key(fig)
    ax.text(1.22, -0.02, r"$\times 2$", fontsize=26, ha="left", va="center", color=MUTED)   # (0,1) and (1,0) land here
    fig.savefig(f"{OUT}/s1-xor.svg", facecolor="white")
    fig.savefig(f"{OUT}/s1-xor.png", dpi=250, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    neuron(False); neuron(True); linsep(); xor()
    print("wrote", OUT)
