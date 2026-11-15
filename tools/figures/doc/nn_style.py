"""
nn_style.py - the standard look for neural-network diagrams in the DL workshop.

One visual language, reused by every network figure:
  * units are white circles with a thick black outline; hidden/output units carry a
    small dotted-axes sigmoid icon, inputs carry their symbol (x_1, x_j, x_d)
  * connections are grey arrows; emphasis = darker / thicker arrows, the rest fade to light grey
  * bias units are small circles holding a grey "1"
  * labels are Computer-Modern maths (bold W, b, h; italic x, f); ellipses are small grey dots
  * y grows downward in layout units; one unit = 1/150 inch

Usage:
    from nn_style import Canvas
    c = Canvas(1130, 1170)
    c.node((300, 200), icon="sigmoid")
    c.arrow((300, 400), (300, 200))
    c.save("my-figure", ".")        # writes my-figure.svg and my-figure.png
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"

# ---------- palette & widths ----------
EDGE = "#111111"         # node outlines
TEXT = "#111111"
ARROW = "#808080"        # default connection
ARROW_LIGHT = "#c4c4c4"  # de-emphasised connection
ARROW_DARK = "#4a4a4a"   # emphasised connection
ICON = "#7a7a7a"         # sigmoid curve
DOT = "#9a9a9a"          # dotted axes in the icon
MUTED = "#777777"        # secondary text
# muted accent palette (used for highlighting the idea a figure is about; everything else stays grey)
BLUE = "#5f86a8"
TEAL = "#5f9c92"
OCHRE = "#c9a24f"
TERRA = "#c47f62"
PLUM = "#8f739b"
SAGE = "#8da56c"
LW_NODE = 5.0
LW_ARROW = 3.4
HEAD = 26
GAP = 6


def center_ink(fig, ax, t, cx, cy):
    """Shift text artist t so the centre of its drawn glyphs (not its font box) sits at (cx, cy)."""
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    t.set_position((cx + (cx - (x0 + x1) / 2), cy + (cy - (y0 + y1) / 2)))


class Canvas:
    def __init__(self, W, H, dpi=150):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    # ----- primitives -----
    def node(self, c, r=70, icon=None, label=None, fs=34, lw=LW_NODE, fc="white",
             ec=EDGE, label_color=TEXT, z=3, icon_color=ICON):
        x0, y0 = c
        self.ax.add_patch(Circle(c, r, fc=fc, ec=ec, lw=lw, zorder=z))
        if icon in ("sigmoid", "tanh", "identity", "exp", "relu"):
            L = 0.82 * r
            self.ax.plot([x0 - L, x0 + L], [y0, y0], ls=(0, (1, 3)), lw=max(1.2, r / 35),
                         color=DOT, zorder=z + 1)
            self.ax.plot([x0, x0], [y0 - L, y0 + L], ls=(0, (1, 3)), lw=max(1.2, r / 35),
                         color=DOT, zorder=z + 1)
            Lc = 0.74 * r
            t = np.linspace(-Lc, Lc, 120)
            if icon == "relu":                           # max(0, z): flat, then a straight rise
                yy = np.where(t > 0, -0.85 * t, 0.0) + 0.3 * Lc
            elif icon == "identity":                       # straight line: no squashing (regression head)
                yy = -0.62 * t
            elif icon == "exp":                          # e^z, the per-unit half of softmax (then normalised)
                u = t / Lc
                yy = -(0.95 * Lc) * (np.exp(1.6 * u) - 1) / (np.exp(1.6) - 1) * 0.8
                yy = yy + 0.25 * Lc
            else:
                yy = -0.46 * Lc * np.tanh(t / (0.45 * Lc))
            self.ax.plot(x0 + t, y0 + yy, color=icon_color,
                         lw=max(2.0, r / 20), zorder=z + 2, solid_capstyle="round")
        if label:
            t = self.ax.text(x0, y0, label, ha="center", va="center", fontsize=fs,
                             color=label_color, zorder=z + 3)
            center_ink(self.fig, self.ax, t, x0, y0)

    def arrow(self, p, q, rp=70, rq=70, color=ARROW, lw=LW_ARROW, head=HEAD, rad=0.0,
              z=1, gap=GAP, ls="-"):
        """Arrow from the outline of node p (radius rp) to the outline of node q (radius rq)."""
        p, q = np.array(p, float), np.array(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        a = p + d * (rp + gap * 0.4)
        b = q - d * (rq + gap)
        self.ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, ls=ls,
            shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter",
            connectionstyle=f"arc3,rad={rad}"))

    def line(self, p, q, rp=70, rq=70, color=ARROW, lw=LW_ARROW, z=1, gap=0):
        """Plain edge (no arrowhead), clipped to the two outlines."""
        p, q = np.array(p, float), np.array(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        a, b = p + d * (rp + gap), q - d * (rq + gap)
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=z,
                     solid_capstyle="round")

    def text(self, x, y, s, fs=30, color=TEXT, ha="center", va="center", z=7, **kw):
        self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, zorder=z, **kw)

    def dots(self, x, y, fs=22, color="#555555"):
        self.ax.text(x, y, r"$\cdots$", ha="center", va="center", fontsize=fs, color=color)

    def save(self, stem, outdir=".", png_dpi=250):
        self.fig.savefig(f"{outdir}/{stem}.svg", facecolor="white")
        self.fig.savefig(f"{outdir}/{stem}.png", dpi=png_dpi, facecolor="white")
        plt.close(self.fig)
