"""Shared helpers for the Day 2 code-generated figures (house style: nn_style.py / plot_style.py)."""
import os
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from nn_style import Canvas, EDGE, MUTED, ARROW, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE  # noqa: F401

OUT = os.path.dirname(os.path.abspath(__file__))
ACT = "#b3302f"          # activation g, red, only inside units
GREY = "#9a9a9a"
INK = "#111111"


def tint(hexcol, t):
    """Blend a colour with white: t=1 full colour, t=0 white."""
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((255 + (h - 255) * t).astype(int))


def box(c, cx, cy, w, h, label=None, ec=EDGE, fc="white", lw=5.0, fs=30, r=22, color=INK):
    c.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                  boxstyle=f"round,pad=0,rounding_size={r}",
                                  fc=fc, ec=ec, lw=lw, zorder=3))
    if label:
        c.text(cx, cy, label, fs=fs, z=6, color=color)


def cell(c, x, y, w, h, fc, ec="white", lw=3, z=2):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def seg(c, p, q, color=ARROW, lw=3.4, head=False, ls="-"):
    if head:
        c.arrow(p, q, 0, 0, color=color, lw=lw, gap=0, ls=ls)
    else:
        c.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=1,
                  solid_capstyle="round", ls=ls)


def mtick(vals, fmt="{:g}"):
    """Tick labels as Computer-Modern maths."""
    return [f"${fmt.format(v)}$" for v in vals]
