"""
s1-linear-collapse: without an activation, two layers collapse into one.
(x W1 + b1) W2 + b2  =  x (W1 W2) + (b1 W2 + b2)
Shapes: x 1x4, W1 4x3 (layer-1 blue), W2 3x2 (layer-2 teal); the product W1W2 is 4x2 (blue-teal mix).
Run: python s1-linear-collapse.py [outdir]
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import Rectangle
from nn_style import Canvas, MUTED, BLUE, TEAL

OUT = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.dirname(__import__("os").path.abspath(__file__))
GREY = "#d9d9d9"


def tint(hexcol, t):
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((255 + (h - 255) * t).astype(int))


def mix(a, b):
    ha = np.array([int(a[i:i + 2], 16) for i in (1, 3, 5)])
    hb = np.array([int(b[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple(((ha + hb) / 2).astype(int))


S = 46
c = Canvas(1400, 820)


def mat(x0, yc, r, k, fc, name, shape, ec="#888888", namecol="#111111", nfs=30):
    """r x k grid with its left edge at x0, vertically centred on yc; returns right edge."""
    y0 = yc - r * S / 2
    for i in range(r):
        for j in range(k):
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec=ec, lw=2, zorder=3))
    cx = x0 + k * S / 2
    c.text(cx, y0 - 34, name, fs=nfs, color=namecol)
    c.text(cx, y0 + r * S + 32, shape, fs=20, color=MUTED)
    return x0 + k * S


def op(x, y, s, fs=34, color="#555555"):
    c.text(x, y, s, fs=fs, color=color)
    return x


P1, P2 = tint(BLUE, 0.35), tint(TEAL, 0.35)
PM = mix(P1, P2)
G = 100                                   # gap taken by an operator sign
# ---- row 1: two layers, no activation in between
y = 230
e = 30
op(e + 15, y, r"$($", fs=60); e += 45
e = mat(e, y, 1, 4, GREY, r"$\mathbf{x}$", r"$1\times 4$")
op(e + G / 2, y, r"$\times$"); e += G
e = mat(e, y, 4, 3, P1, r"$\mathbf{W}^{(1)}$", r"$4\times 3$", namecol=BLUE)
op(e + G / 2, y, r"$+$"); e += G
e = mat(e, y, 1, 3, P1, r"$\mathbf{b}^{(1)}$", r"$1\times 3$", namecol=BLUE)
op(e + 25, y, r"$)$", fs=60); e += 55
op(e + G / 2, y, r"$\times$"); e += G
e = mat(e, y, 3, 2, P2, r"$\mathbf{W}^{(2)}$", r"$3\times 2$", namecol=TEAL)
op(e + G / 2, y, r"$+$"); e += G
e = mat(e, y, 1, 2, P2, r"$\mathbf{b}^{(2)}$", r"$1\times 2$", namecol=TEAL)
W = e + 40
# ---- row 2: one layer
y = 640
e = 30
op(e + 20, y, r"$=$"); e += 70
e = mat(e, y, 1, 4, GREY, r"$\mathbf{x}$", r"$1\times 4$")
op(e + G / 2, y, r"$\times$"); e += G
e = mat(e, y, 4, 2, PM, r"$\mathbf{W}^{(1)}\mathbf{W}^{(2)}$", r"$4\times 2$", nfs=26)
op(e + G / 2, y, r"$+$"); e += G + 120
e = mat(e, y, 1, 2, GREY, r"$\mathbf{b}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$", r"$1\times 2$", nfs=24)
c.ax.set_xlim(0, W)
c.save("s1-linear-collapse", OUT)
print("wrote", OUT)
