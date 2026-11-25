"""S6.? ViTs · Locality built in vs learned. What one position can 'see' on a 14 x 14 grid:
a CNN's 3 x 3 window in layer 1 (GOLD), the 7 x 7 region it reaches after 3 stacked 3 x 3
layers, and a ViT patch in layer 1, which attends to every patch at once (TEAL = attention;
the shading is an illustrative attention pattern, not a trained model's)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.patches import Rectangle
from dlstyle import *


def scene(size=224):
    """Same synthetic greyscale image as vit_patch_pipeline."""
    y, x = np.mgrid[0:size, 0:size] / size
    img = 0.78 - 0.25 * y
    img = np.where((x - 0.74) ** 2 + (y - 0.24) ** 2 < 0.012, 0.95, img)
    hill = 0.62 + 0.08 * np.sin(6 * x + 0.5)
    img = np.where(y > hill, 0.42 + 0.12 * (y - hill), img)
    house = (x > 0.18) & (x < 0.42) & (y > 0.50) & (y < 0.74)
    img = np.where(house, 0.28, img)
    roof = (y < 0.50) & (y > 0.36) & (np.abs(x - 0.30) < (y - 0.36) * 1.0)
    img = np.where(roof, 0.18, img)
    door = (x > 0.27) & (x < 0.33) & (y > 0.62) & (y < 0.74)
    return np.where(door, 0.60, img)


IMG = scene()
G, P = 14, 16
qr, qc = 10, 7                     # the query position (row, col): on the hillside
means = IMG.reshape(G, P, G, P).mean(axis=(1, 3))

# illustrative attention from the query patch: similar-looking patches anywhere get weight
rng = np.random.default_rng(3)
sim = -((means - means[qr, qc]) ** 2) / 0.01
att = np.exp(sim) * rng.uniform(0.25, 1.0, size=(G, G)) + 0.04
att /= att.sum()

S = 3.0
fig, ax = canvas(3 * S + 2 * 0.9 + 0.4, S + 1.5)
c = S / G


def panel(x0, title, sub):
    y0 = 0.7
    ax.imshow(IMG, cmap="gray", vmin=-0.6, vmax=1.3, extent=(x0, x0 + S, y0, y0 + S), zorder=1,
              interpolation="nearest")
    for k in range(G + 1):
        line(ax, [x0 + k * c] * 2, [y0, y0 + S], color=WHITE, lw=0.5, z=2)
        line(ax, [x0, x0 + S], [y0 + k * c] * 2, color=WHITE, lw=0.5, z=2)
    label(ax, x0 + S / 2, y0 + S + 0.42, title, size=BASE + 2)
    label(ax, x0 + S / 2, y0 - 0.28, sub, color=GREY, size=SMALL)
    return x0, y0


def cell_xy(x0, y0, r, col):
    return x0 + col * c, y0 + S - (r + 1) * c


def query(x0, y0):
    x, y = cell_xy(x0, y0, qr, qc)
    ax.add_patch(Rectangle((x, y), c, c, fc="none", ec=INK, lw=2.2, zorder=6))


def window(x0, y0, half):
    x, y = cell_xy(x0, y0, qr + half, qc - half)
    w = (2 * half + 1) * c
    ax.add_patch(Rectangle((x, y), w, w, fc=GOLD, alpha=0.38, ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y), w, w, fc="none", ec=GOLD, lw=2.4, zorder=4))


xs = [0.2 + i * (S + 0.9) for i in range(3)]

x0, y0 = panel(xs[0], "CNN, layer 1", r"$3 \times 3$ window")
window(x0, y0, 1)
query(x0, y0)

x0, y0 = panel(xs[1], "CNN, layer 3", r"$7 \times 7$ region")
window(x0, y0, 3)
query(x0, y0)

x0, y0 = panel(xs[2], "ViT, layer 1", r"all $14 \times 14$ patches")
a = att / att.max()
for r in range(G):
    for col in range(G):
        x, y = cell_xy(x0, y0, r, col)
        ax.add_patch(Rectangle((x, y), c, c, fc=TEAL, alpha=0.85 * a[r, col], ec="none",
                               zorder=3))
query(x0, y0)

save(fig, "vit_receptive_field")
