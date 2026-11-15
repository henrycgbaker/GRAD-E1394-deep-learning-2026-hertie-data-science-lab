"""
Shared helpers for the S3 / S4 figures (house style: nn_style.py + plot_style.py).
Canvas coordinates: y grows downward, one unit = 1/150 inch.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch
from nn_style import (Canvas, EDGE, TEXT, ARROW, ARROW_LIGHT, ARROW_DARK, MUTED,
                      BLUE, TEAL, OCHRE, TERRA, PLUM, SAGE, LW_ARROW, HEAD)

OUT = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
RED = "#b3302f"          # reserved: the activation g and its curve inside units
GRID = "#9aa3ad"         # thin cell borders


def tint(hex_color, t):
    """Mix a colour with white: t=0 -> white, t=1 -> the colour."""
    h = hex_color.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)
    m = 255 + (c - 255) * t
    return "#%02x%02x%02x" % tuple(np.round(m).astype(int))


def box(c, x, y, w, h, fc="white", ec=EDGE, lw=3.0, ls="-", r=14, z=2):
    """Rounded box with top-left corner (x, y)."""
    c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                  fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def rect(c, x, y, w, h, fc="white", ec=EDGE, lw=2.0, z=2, ls="-"):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def grid(c, x, y, vals, cell, fcs=None, fmt="{:g}", fs=26, ec=GRID, lw=1.6, tc=None, z=3,
         outline=EDGE, outline_lw=3.0, show=True):
    """Draw a matrix of cells, top-left at (x, y). fcs: same-shape array of face colours."""
    vals = np.asarray(vals)
    n, m = vals.shape
    for i in range(n):
        for j in range(m):
            fc = "white" if fcs is None else fcs[i][j]
            rect(c, x + j * cell, y + i * cell, cell, cell, fc=fc, ec=ec, lw=lw, z=z)
            if show:
                col = TEXT if tc is None else tc[i][j]
                s = fmt(vals[i, j]) if callable(fmt) else fmt.format(vals[i, j])
                if not s.startswith("$"):
                    s = f"${s}$"
                c.text(x + (j + .5) * cell, y + (i + .5) * cell, s, fs=fs, color=col, z=z + 2)
    if outline:
        rect(c, x, y, m * cell, n * cell, fc="none", ec=outline, lw=outline_lw, z=z + 1)


def grey_cells(vals, vmin, vmax):
    """Greyscale face colours (black = vmin, white = vmax) and readable text colours."""
    vals = np.asarray(vals, float)
    t = (vals - vmin) / (vmax - vmin)
    fcs = [["#%02x%02x%02x" % ((int(round(30 + 225 * v)),) * 3) for v in row] for row in t]
    tcs = [["white" if v < 0.55 else TEXT for v in row] for row in t]
    return fcs, tcs


def harrow(c, p, q, color=ARROW, lw=LW_ARROW, head=HEAD, rad=0.0, z=1, ls="-"):
    """Arrow between two points (no node clipping)."""
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter", ls=ls,
                                   connectionstyle=f"arc3,rad={rad}"))


def slab(c, x, y, w, h, d, fc, ec, lw=2.6, z=2):
    """A 3-D block: front face top-left (x, y), size w x h, depth offset d (up-right)."""
    c.ax.add_patch(Polygon([(x, y), (x + d, y - d), (x + w + d, y - d), (x + w, y)], closed=True,
                           fc=tint(ec, 0.12), ec=ec, lw=lw, zorder=z, joinstyle="round"))
    c.ax.add_patch(Polygon([(x + w, y), (x + w + d, y - d), (x + w + d, y + h - d), (x + w, y + h)],
                           closed=True, fc=tint(ec, 0.12), ec=ec, lw=lw, zorder=z, joinstyle="round"))
    rect(c, x, y, w, h, fc=fc, ec=ec, lw=lw, z=z + 1)
