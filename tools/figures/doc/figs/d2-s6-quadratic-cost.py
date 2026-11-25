"""d2-s6-quadratic-cost: the n x n attention weights at n = 8, 64 and 512, drawn to the same scale (one cell is the
same size in all three), then the growth as a curve: attention scores per head and layer (n^2) against the steps
of a recurrence (n), on a log scale from n = 1 to 4,096.
Frames -1..-4: n = 8 (with a zoom so its 64 cells are visible) | + n = 64 | + n = 512 | + the curve.
Colours: attention weights plum (as everywhere in S5/S6), the recurrence terracotta (W_hh in S5).
2026-11-25 C3 restyle (c3_style.py): the weight tables A are data, so grey (nonnegative scale) in a thin near-black
frame with a plum glow (decision 1b); the n = 8 zoom is a C3 block. The growth curve keeps its plum line (a plot)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from c3_style import block, glow, shade as c3shade, FRAME as C3FRAME
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, C_A, TERRA, tint, W, T, snap, write_gif)

CW, CH = 2700, 1300
BASE = 1080                         # common bottom edge of the squares
U = 900 / 512                       # one cell, in canvas units: n = 512 is 900 units wide
XSQ = {8: 120, 64: 330, 512: 560}


def square(c, n, x):
    side = n * U
    glow(c, x, BASE - side, side, side, C_A, n=5, step=2.2)
    c.ax.add_patch(Rectangle((x, BASE - side), side, side, fc=c3shade(0.25, prob=True), ec=C3FRAME, lw=1.9,
                             zorder=3, joinstyle="miter"))
    lab = {8: r"$64$", 64: r"$4{,}096$", 512: r"$262{,}144$"}[n]
    c.text(x + side / 2, BASE + 42, rf"$n = {n}$", fs=27)
    c.text(x + side / 2, BASE + 90, lab, fs=24, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    square(c, 8, XSQ[8])
    # zoom of n = 8 so its cells show
    zx, zy, zs = 60, 520, 26
    A8 = np.random.default_rng(8).dirichlet(np.ones(8) * 0.8, 8)          # illustrative weights, rows sum to 1
    glow(c, zx, zy, 8 * zs, 8 * zs, C_A)
    block(c, zx, zy, A8 / A8.max(), S=zs, prob=True, grid_lw=1.2)
    s8 = 8 * U
    for (ax_, ay), (bx, by) in (((zx, zy + 8 * zs), (XSQ[8], BASE - s8)),
                                ((zx + 8 * zs, zy + 8 * zs), (XSQ[8] + s8, BASE - s8))):
        c.ax.plot([ax_, bx], [ay, by], color="#9a9a9a", lw=1.6, ls=(0, (4, 4)), zorder=2)
    c.text(zx + 4 * zs, zy - 48, W("zoomed in"), fs=22, color=MUTED)
    if k >= 1:
        square(c, 64, XSQ[64])
    if k >= 2:
        square(c, 512, XSQ[512])
    if k >= 3:                                   # log-scale growth curve, drawn by hand on the canvas
        gx0, gx1, gy0, gy1 = 1640, 2560, 1000, 250
        nmax, ymax = 4096, 4096 ** 2
        X = lambda v: gx0 + np.log2(v) / np.log2(nmax) * (gx1 - gx0)                   # noqa: E731
        Y = lambda v: gy0 - np.log10(v) / np.log10(ymax) * (gy0 - gy1)                  # noqa: E731
        c.ax.annotate("", xy=(gx1 + 30, gy0), xytext=(gx0, gy0),
                      arrowprops=dict(arrowstyle="-|>", lw=2.6, color=INK, mutation_scale=22))
        c.ax.annotate("", xy=(gx0, gy1 - 40), xytext=(gx0, gy0),
                      arrowprops=dict(arrowstyle="-|>", lw=2.6, color=INK, mutation_scale=22))
        for v in (1, 8, 64, 512, 4096):
            c.ax.plot([X(v)] * 2, [gy0, gy0 + 10], color=INK, lw=2)
            c.text(X(v), gy0 + 40, rf"${v:,}$".replace(",", "{,}"), fs=22, color=MUTED)
        for e in (0, 2, 4, 6):
            c.ax.plot([gx0 - 10, gx0], [Y(10 ** e)] * 2, color=INK, lw=2)
            c.text(gx0 - 18, Y(10 ** e), rf"$10^{e}$", fs=22, color=MUTED, ha="right")
        c.text((gx0 + gx1) / 2, gy0 + 92, W("tokens ") + r"$n$", fs=24, color=MUTED)
        ns = 2 ** np.linspace(0, 12, 200)
        c.ax.plot([X(v) for v in ns], [Y(v ** 2) for v in ns], color=C_A, lw=4, zorder=4)
        c.ax.plot([X(v) for v in ns], [Y(v) for v in ns], color=TERRA, lw=4, zorder=4)
        for v in (8, 64, 512):
            c.ax.plot([X(v)], [Y(v ** 2)], "o", ms=11, color=C_A, zorder=5)
            c.ax.plot([X(v)], [Y(v)], "o", ms=11, color=TERRA, zorder=5)
        c.text(X(1200), Y(1200 ** 2) - 40, W("attention: ") + r"$n^2$" + W(" scores"), fs=25, color=C_A, ha="right")
        c.text(X(4096), Y(512) + 85, W("recurrence: ") + r"$n$" + W(" steps"), fs=25, color=TERRA, ha="right")
        c.text(gx0 + 20, gy1 - 50, W("per head and layer, log scale"), fs=22, color=MUTED, ha="left")
    return c

def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 90, 1225)


if __name__ == "__main__":
    name = "d2-s6-quadratic-cost"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(4)]
    draw(3).save(name, OUT)
    write_gif(frames, [2600, 2600, 3200, 5000], f"{name}.gif")
    print(name, "4 frames")
