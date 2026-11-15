"""s4-notes-figs: two S4 figures redrawn in house style from ideas in the companion notes (ch. 4).
  s4-window-to-map    a real tile, one 3x3 window, the kernel, and the one output it makes (after notes Fig 4.3)
  s4-dense-vs-local   a dense unit (every pixel, its own weight) next to conv units (a window, the same 9 weights)
                      (after notes Figs 4.6 and 4.11)
Colour rule: image grey, kernel blue (one hue, deeper = larger), feature map plum (one hue, deeper = larger)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from s34_common import (Canvas, grid, grey_cells, rect, tint, BLUE, PLUM, OCHRE, MUTED, TEXT, OUT)

T = lambda s: r"$\mathrm{" + s.replace(" x ", r" \times ").replace(" ", r"\ ") + "}$"   # noqa: E731
G = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L")) / 255.0
K = np.array([[-1, 0, 1]] * 3)
PMAP = LinearSegmentedColormap.from_list("plum", ["white", PLUM])


def kcells(Kv):
    lo, hi = float(Kv.min()), float(Kv.max())
    return [[tint(BLUE, 0.12 + 0.72 * (v - lo) / (hi - lo)) for v in row] for row in Kv]


def labels(c, x, ytop, ybot, title, sym, dims):
    c.text(x, ytop - 48, T(title), fs=32)
    c.text(x, ybot + 60, sym, fs=38)
    c.text(x, ybot + 132, dims, fs=24, color=MUTED)


def window_to_map():
    M = np.array([[(G[i:i + 3, j:j + 3] * K).sum() for j in range(62)] for i in range(62)])
    R = np.maximum(M, 0)
    sub = R[8:30, :]                              # pick the strongest response on the road edge (upper half)
    wi, wj = np.unravel_index(sub.argmax(), sub.shape)
    wi += 8
    c = Canvas(2420, 960)
    S, X0, Y0 = 560, 60, 130
    k = S / 64
    c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(X0, X0 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
    rect(c, X0, Y0, S, S, fc="none", lw=2.5, z=3)
    wx, wy = X0 + wj * k, Y0 + wi * k
    rect(c, wx, wy, 3 * k, 3 * k, fc="none", ec=OCHRE, lw=5, z=6)
    CELL = 100
    KX, KY = 900, Y0 + S / 2 - 1.5 * CELL
    grid(c, KX, KY, K, CELL, fcs=kcells(K), fmt=lambda v: f"{v:+d}" if v else "0", fs=27)
    M0 = 1700
    c.ax.imshow(R, cmap=PMAP, vmin=0, vmax=float(R.max()), extent=(M0, M0 + S, Y0 + S, Y0), zorder=2,
                interpolation="nearest")
    rect(c, M0, Y0, S, S, fc="none", lw=2.5, z=3)
    k2 = S / 62
    ox, oy = M0 + wj * k2, Y0 + wi * k2
    rect(c, ox, oy, k2, k2, fc="none", ec=OCHRE, lw=5, z=6)
    # the window feeds the kernel; the kernel writes one number
    for (ax_, ay_), (bx_, by_) in (((wx + 3 * k, wy), (KX, KY)), ((wx + 3 * k, wy + 3 * k), (KX, KY + 3 * CELL)),
                                   ((KX + 3 * CELL, KY + 1.5 * CELL), (ox, oy + k2 / 2))):
        c.ax.plot([ax_, bx_], [ay_, by_], color=OCHRE, lw=2.4, zorder=5, solid_capstyle="round")
    c.text((X0 + S + KX) / 2 + 40, KY + 3 * CELL + 70, r"$\star$", fs=52)
    c.text((KX + 3 * CELL + M0) / 2, KY + 3 * CELL + 70, r"$=$", fs=52)
    labels(c, X0 + S / 2, Y0, Y0 + S, "image", r"$X$", r"$64 \times 64$")
    labels(c, KX + 1.5 * CELL, KY, KY + 3 * CELL, "kernel", r"$W$", r"$3 \times 3$")
    labels(c, M0 + S / 2, Y0, Y0 + S, "feature map", r"$\mathrm{ReLU}(X \star W)$", r"$62 \times 62$")
    c.save("s4-window-to-map", OUT)
    return wi, wj


def dense_vs_local():
    P = G[18:24, 20:26]                          # a 6 x 6 patch of the tile as the input grid
    n, CELL = 6, 64
    c = Canvas(2300, 900)
    fx, tx = grey_cells(P, 0, 1)

    def pix(x0, y0):
        grid(c, x0, y0, P, CELL, fcs=fx, show=False)
        return [(x0 + (j + .5) * CELL, y0 + (i + .5) * CELL) for i in range(n) for j in range(n)]

    def unit(x, y, r=46):
        c.ax.add_patch(Circle((x, y), r, fc="white", ec=TEXT, lw=4.5, zorder=8))

    # left: one dense unit, every pixel with its own weight (36 different greys)
    x0, y0 = 120, 200
    centres = pix(x0, y0)
    ux, uy = 860, y0 + 3 * CELL
    rng = np.random.default_rng(3)
    for (px, py), t in zip(centres, rng.uniform(0.25, 0.95, len(centres))):
        c.ax.plot([px, ux], [py, uy], color=tint("#555555", t), lw=1.6, zorder=6)
    unit(ux, uy)
    c.text(x0 + 3 * CELL + 250, 60, T("dense layer"), fs=32)
    c.text(x0 + 3 * CELL + 250, 115, T("every pixel, its own weight"), fs=26, color=MUTED)
    # right: three conv units, each on a 3 x 3 window, the SAME nine weights (same nine blues, same order)
    x1 = 1250
    centres = pix(x1, y0)
    shades = [tint(BLUE, t) for t in np.linspace(0.3, 1.0, 9)]
    wins = [(0, 0), (1, 3), (3, 1)]
    ucol = [y0 + 0.9 * CELL, y0 + 3 * CELL, y0 + 5.1 * CELL]
    for (wi, wj), uyy, col in zip(wins, ucol, (OCHRE, OCHRE, OCHRE)):
        rect(c, x1 + wj * CELL, y0 + wi * CELL, 3 * CELL, 3 * CELL, fc="none", ec=col, lw=4, z=7)
        uxx = 2050
        for p in range(3):
            for q in range(3):
                px, py = x1 + (wj + q + .5) * CELL, y0 + (wi + p + .5) * CELL
                c.ax.plot([px, uxx], [py, uyy], color=shades[3 * p + q], lw=2.2, zorder=6)
        unit(uxx, uyy)
    c.text(x1 + 3 * CELL + 300, 60, T("convolution"), fs=32)
    c.text(x1 + 3 * CELL + 300, 115, T("one window, the same 9 weights everywhere"), fs=26, color=MUTED)
    c.text(x0 + 3 * CELL, y0 + 6 * CELL + 70, T("36 weights for one unit"), fs=26, color=MUTED)
    c.text(x1 + 3 * CELL + 120, y0 + 6 * CELL + 70, T("9 weights, reused by every unit"), fs=26, color=MUTED)
    c.save("s4-dense-vs-local", OUT)


print(window_to_map())
dense_vs_local()
