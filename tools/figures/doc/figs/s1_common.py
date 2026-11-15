"""Shared helpers for the Day 1 (S0-S2) code-generated figures (house style: nn_style.py / plot_style.py)."""
import os
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from nn_style import Canvas, EDGE, MUTED, ARROW, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE  # noqa: F401

OUT = os.path.dirname(os.path.abspath(__file__))
ACT = "#b3302f"          # activation g, red (reserved)
GREY = "#9a9a9a"
LIGHT = "#c4c4c4"
INK = "#111111"
LAYER = [BLUE, TEAL, PLUM]


def tint(hexcol, t):
    """Blend a colour with white: t=1 full colour, t=0 white."""
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((255 + (h - 255) * t).astype(int))


def W(s, bf=False):
    """Plain words in Computer Modern (mathrm / mathbf)."""
    f = "mathbf" if bf else "mathrm"
    s = s.replace(",", "{,}").replace(" ", r"\ ").replace("-", "}\\text{-}\\" + f + "{").replace("&", "}\\text{&}\\" + f + "{")
    return rf"$\{f}{{{s}}}$"


def box(c, cx, cy, w, h, label=None, ec=EDGE, fc="white", lw=4.0, fs=28, r=18, color=INK, ls="-", z=3):
    c.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                  boxstyle=f"round,pad=0,rounding_size={r}",
                                  fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))
    if label:
        c.text(cx, cy, label, fs=fs, z=z + 3, color=color)


def arr(c, p, q, color=ARROW, lw=3.4, head=24, rad=0.0, z=2, ls="-"):
    """Plain arrow from point p to point q (no node clipping)."""
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter",
                                   connectionstyle=f"arc3,rad={rad}"))


def grid(c, x0, y0, rows, cols, S, fill, ec="#8a8a8a", lw=1.6, z=2, ls="-"):
    """fill: colour, or function (i, j) -> colour (None = ghost cell)."""
    for i in range(rows):
        for j in range(cols):
            fc = fill(i, j) if callable(fill) else fill
            if fc is None:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#fbfbfb", ec="#dddddd",
                                         lw=1.2, ls=(0, (3, 3)), zorder=z))
            else:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def outline(c, x0, y0, rows, cols, S, color, lw=4.5, z=4):
    c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * S, fc="none", ec=color, lw=lw, zorder=z))


def op(c, x, y, s, fs=34):
    if s == "g":
        c.text(x, y, r"$\longrightarrow$", fs=fs, color="#555555")
        c.text(x, y - 36, r"$g$", fs=fs - 6, color=ACT)
    else:
        c.text(x, y, s, fs=fs, color="#555555")
