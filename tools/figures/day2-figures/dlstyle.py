"""
dlstyle — the shared figure style for the DL Workshop (Day 1 look, used for Day 2).

Every figure in the workshop is a matplotlib script that imports this module, so a
figure can always be regenerated from code:  python figs/<name>.py  ->  png/<name>.png

Look (taken from the Day 1 figures):
  * Computer Modern everywhere (serif text + mathtext 'cm'); no TeX install needed.
  * Black ink for the main labels, grey (#808080) for secondary labels (dimensions, notes).
  * Thin light-grey boxes on white / very light fills; ONE muted accent colour carries
    each figure's key idea. Everything else stays grey.
  * Maths conventions: bold upright for vectors/matrices (\\mathbf{x}, \\mathbf{W}),
    italic for scalars (n, d, z); row vectors (x is 1 x d, xW + b).
  * Matrix/grid labels: full name on top (black), the indexed piece the figure picks out
    just below it (in its colour), dimensions alone at the bottom (grey, smaller).
  * Explanatory sentences go in the doc caption, not in the figure.
"""
from __future__ import annotations

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from matplotlib.colors import to_rgb

# ---------------------------------------------------------------------------
# Palette (sampled from the Day 1 PNGs)
# ---------------------------------------------------------------------------
BLUE = "#5f86a8"     # layer 1 / weights / the default accent
TEAL = "#5f9c92"     # layer 2 / second accent
PURPLE = "#8f739b"   # output layer / third accent
RED = "#b3302f"      # activations / non-linearities / "the thing that bites"
GOLD = "#c9a24f"     # highlight window / selection
SAGE = "#87a064"     # extra categorical (e.g. channel G)
TERRA = "#c1785a"    # extra categorical (e.g. channel R)

INK = "#111111"      # node outlines, main text
GREY = "#808080"     # secondary text: dimensions, notes, arrows that are plumbing
RULE = "#c8c8c8"     # box borders, residual lines, greyed-out parts
PANEL = "#f7f7f7"    # panel / group fill
CELL = "#eeeeee"     # neutral matrix cells
WHITE = "#ffffff"

ACCENTS = [BLUE, TEAL, PURPLE, RED, GOLD, SAGE, TERRA]


def tint(color: str, amount: float = 0.18) -> str:
    """Mix `color` with white: amount=1 -> the colour, amount=0 -> white."""
    r, g, b = to_rgb(color)
    mix = lambda c: 1 - amount * (1 - c)
    return "#%02x%02x%02x" % tuple(int(round(255 * mix(c))) for c in (r, g, b))


# Diverging scale for signed values (kernels, feature maps, attention logits):
# blue (negative) -> white (0) -> red (positive)
from matplotlib.colors import LinearSegmentedColormap

DIVERGING = LinearSegmentedColormap.from_list("dl_div", [BLUE, WHITE, RED])
# Sequential scale for non-negative values (attention weights, probabilities)
SEQUENTIAL = LinearSegmentedColormap.from_list("dl_seq", [WHITE, BLUE])

# ---------------------------------------------------------------------------
# rcParams
# ---------------------------------------------------------------------------
BASE = 14  # pt; main labels. Secondary labels use SMALL.
SMALL = 11
TINY = 9.5


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": BASE,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 1.2,
        "lines.linewidth": 2.2,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "savefig.facecolor": WHITE,
        "figure.facecolor": WHITE,
    })


setup()

BOLD = {"fontfamily": "cmb10"}  # bold text (non-maths), e.g. panel titles


# ---------------------------------------------------------------------------
# Diagram canvas and primitives (data units = inches at scale 1)
# ---------------------------------------------------------------------------
def canvas(w: float, h: float, scale: float = 1.0):
    """A blank diagram canvas w x h (data units); returns (fig, ax)."""
    fig = plt.figure(figsize=(w * scale, h * scale))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, cx, cy, w, h, label="", *, edge=RULE, fill=WHITE, lw=1.6, text=INK,
        size=BASE, bold=False, radius=0.08, ls="-", z=2, **kw):
    """Rounded box centred at (cx, cy)."""
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       fc=fill, ec=edge, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if label:
        ax.text(cx, cy, label, ha="center", va="center", color=text, fontsize=size,
                zorder=z + 1, **(BOLD if bold else {}), **kw)
    return p


def accent_box(ax, cx, cy, w, h, label="", color=BLUE, **kw):
    """The figure's key element: accent border + light tint of the same colour."""
    kw.setdefault("lw", 2.2)
    return box(ax, cx, cy, w, h, label, edge=color, fill=tint(color, 0.12), **kw)


def node(ax, cx, cy, r=0.28, label="", *, edge=INK, fill=WHITE, lw=2.6, size=BASE + 4,
         text=INK, z=3):
    """A network node: white circle with a heavy black outline (Day 1 look)."""
    ax.add_patch(Circle((cx, cy), r, fc=fill, ec=edge, lw=lw, zorder=z))
    if label:
        ax.text(cx, cy, label, ha="center", va="center", fontsize=size, color=text,
                zorder=z + 1)


def plus(ax, cx, cy, r=0.17, **kw):
    """A residual-sum node (circle with +)."""
    node(ax, cx, cy, r, r"$+$", lw=1.8, size=BASE + 2, **kw)


def arrow(ax, p0, p1, color=GREY, lw=1.8, head=14, z=1, ls="-", shrinkA=0, shrinkB=0,
          style="-|>", connection="arc3,rad=0"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=head, color=color,
                        lw=lw, zorder=z, linestyle=ls, shrinkA=shrinkA, shrinkB=shrinkB,
                        connectionstyle=connection, joinstyle="miter")
    ax.add_patch(a)
    return a


def line(ax, xs, ys, color=RULE, lw=1.8, z=1, **kw):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt", **kw)


def dot(ax, x, y, color=GREY, r=0.045, z=3):
    ax.add_patch(Circle((x, y), r, fc=color, ec=color, zorder=z))


def label(ax, x, y, s, *, color=INK, size=BASE, ha="center", va="center", **kw):
    return ax.text(x, y, s, ha=ha, va=va, color=color, fontsize=size, **kw)


def named(ax, x, y, name, dims=None, *, color=INK, size=BASE + 2, gap=0.26,
          dim_size=SMALL, va="center"):
    """A tensor label: name (black or coloured) with its dimensions underneath in grey."""
    label(ax, x, y, name, color=color, size=size, va=va)
    if dims:
        label(ax, x, y - gap, dims, color=GREY, size=dim_size, va=va)


def grid(ax, x0, y0, rows, cols, cell=0.18, *, fill=CELL, edge="#9a9a9a", lw=0.8,
         values=None, cmap=None, vmin=None, vmax=None, z=2):
    """A matrix as a grid of cells; (x0, y0) = bottom-left. values -> coloured by cmap."""
    import numpy as np
    for i in range(rows):
        for j in range(cols):
            fc = fill
            if values is not None and cmap is not None:
                v = values[i][j]
                lo = vmin if vmin is not None else float(np.min(values))
                hi = vmax if vmax is not None else float(np.max(values))
                fc = cmap((v - lo) / (hi - lo + 1e-12))
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (rows - 1 - i) * cell), cell, cell,
                                   fc=fc, ec=edge, lw=lw, zorder=z))
    return (x0, y0, cols * cell, rows * cell)


def matrix(ax, x0, y0, rows, cols, cell=0.18, *, name=None, picked=None, dims=None,
           color=None, **kw):
    """grid() + the matrix labelling rule: name on top (black), the indexed piece the
    figure picks out just below it (coloured), dimensions alone at the bottom (grey)."""
    fill = tint(color, 0.25) if color else CELL
    x, y, w, h = grid(ax, x0, y0, rows, cols, cell, fill=fill, **kw)
    cx = x + w / 2
    top = y + h
    if picked:
        label(ax, cx, top + 0.18, picked, color=color or INK, size=SMALL + 1)
        top += 0.36
    if name:
        label(ax, cx, top + 0.22, name, size=BASE + 2)
    if dims:
        label(ax, cx, y - 0.2, dims, color=GREY, size=SMALL)
    return (x, y, w, h)


def bracket(ax, x, y0, y1, text=None, color=GREY, lw=2.0, tick=0.12, side="left",
            size=BASE + 2):
    """A square bracket spanning y0..y1 (e.g. '× N' for a repeated block)."""
    s = 1 if side == "left" else -1
    ax.plot([x + s * tick, x, x, x + s * tick], [y0, y0, y1, y1], color=color, lw=lw,
            solid_capstyle="butt", zorder=1)
    if text:
        label(ax, x - s * 0.32, (y0 + y1) / 2, text, color=color, size=size)


# ---------------------------------------------------------------------------
# Plot helpers (Day 1 plots: black axes with arrowheads, no box)
# ---------------------------------------------------------------------------
def arrow_axes(ax, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_linewidth(1.6)
    ax.spines["bottom"].set_linewidth(1.6)
    # arrowheads in axes coordinates (safe on log axes too)
    ax.plot(1, 0, ">k", transform=ax.transAxes, clip_on=False, ms=6)
    ax.plot(0, 1, "^k", transform=ax.transAxes, clip_on=False, ms=6)
    ax.tick_params(direction="out", length=4, width=1.2)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def soft_grid(ax):
    ax.grid(True, color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "png")


def save(fig, name: str):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.png")
    fig.savefig(path)
    plt.close(fig)
    print(path)
    return path
