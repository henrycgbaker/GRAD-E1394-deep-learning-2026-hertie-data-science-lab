"""Shared bits for the s4-web-* figures (ideas from the web, redrawn in house style).
Colour rule (as S4): image / input grey; kernel blue (one hue, deeper = larger); feature map / output plum
(one hue, deeper = larger); the window or unit being followed gold. Text: title above, symbol below, dims smaller
below that; the explanation lives in the caption."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from s34_common import (Canvas, grid, grey_cells, rect, tint, harrow, slab, BLUE, TEAL, OCHRE, TERRA, PLUM, SAGE,
                        MUTED, TEXT, EDGE, OUT)

GRIDC = "#9aa3ad"
PMAP = LinearSegmentedColormap.from_list("plum", ["white", PLUM])
TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0


def T(s):
    s = s.replace(" ", r"\ ").replace("×", r"\times ").replace("⋆", r"\star ")
    return r"$\mathrm{" + s + "}$"


def kcol(K, lo=None, hi=None):
    lo = float(np.min(K)) if lo is None else lo
    hi = float(np.max(K)) if hi is None else hi
    f = (lambda v: 0.5) if hi == lo else (lambda v: (v - lo) / (hi - lo))
    return [[tint(BLUE, 0.12 + 0.72 * f(v)) for v in row] for row in K]


def pcol(Y, hi=None):
    hi = float(np.max(Y)) if hi is None else hi
    return [[tint(PLUM, 0.08 + 0.72 * max(v, 0) / hi) if hi else "white" for v in row] for row in Y]


def labels(c, x, ytop, ybot, title=None, sym=None, dims=None, fs=30, gap=48):
    if title:
        c.text(x, ytop - gap, T(title) if not title.startswith("$") else title, fs=fs)
    y = ybot + 52
    if sym:
        c.text(x, y, sym, fs=fs + 4)
        y += 58
    if dims:
        c.text(x, y, dims, fs=fs - 7, color=MUTED)


def corr(X, K, stride=1):
    k = K.shape[0]
    n = (X.shape[0] - k) // stride + 1
    m = (X.shape[1] - k) // stride + 1
    return np.array([[(X[i * stride:i * stride + k, j * stride:j * stride + k] * K).sum() for j in range(m)]
                     for i in range(n)])


def fmt_num(v):
    v = float(v)
    return f"{int(v)}" if v == int(v) else f"{v:g}"


# --- signed grids (kernels and raw feature maps): one diverging scale, as in CS231n / Distill (RdBu-style) --------
# red = positive, white = 0, blue = negative; depth of colour = size of the value. Each grid scaled to its own max |v|.
RED = "#b3302f"
DMAP = LinearSegmentedColormap.from_list("blue-white-red", [BLUE, "white", RED])


def dcol(Y, lim=None):
    lim = float(np.max(np.abs(Y))) if lim is None else lim
    def one(v):
        if not lim or v == 0:
            return "white"
        return tint(RED if v > 0 else BLUE, 0.12 + 0.68 * min(abs(v) / lim, 1))
    return [[one(v) for v in row] for row in Y]


def dkey(c, xc, y, w=240, h=22, fs=22):
    """a small colour key, centred at xc: -  0  +"""
    c.ax.imshow(np.linspace(-1, 1, 200).reshape(1, -1), cmap=DMAP, vmin=-1, vmax=1, aspect="auto",
                extent=(xc - w / 2, xc + w / 2, y + h, y), zorder=2)
    rect(c, xc - w / 2, y, w, h, fc="none", ec=GRIDC, lw=1.4, z=3)
    for xx, s in ((xc - w / 2, r"$-$"), (xc, r"$0$"), (xc + w / 2, r"$+$")):
        c.text(xx, y + h + 28, s, fs=fs, color=MUTED)
