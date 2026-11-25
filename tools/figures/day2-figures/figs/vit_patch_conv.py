"""S6.? ViTs (Go deeper) · The patch embedding is a strided convolution. A P x P kernel with
stride P covers non-overlapping windows, each exactly one patch, so the d kernels produce d
feature maps of 14 x 14; read out position by position they are the n x d patch tokens X_p E.
Kernel j is column j of E reshaped to P x P x C. Image grey; the kernel (a weight) on the
diverging blue (-) / white (0) / red (+) scale; the feature map and the tokens are data, so
greyscale (g = 0.72 - 0.20 v on v / max|v|; negatives lighter, positives darker); the window and its output cell are GOLD; the
kernel index j is BLUE (layer-1 weights). The single channel shown is the grey image."""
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
P, G = 16, 14
pr, pc = 5, 3                                   # the window the figure follows

# a kernel that responds to "dark below light" (a horizontal edge), lightly noisy
rng = np.random.default_rng(0)
yy = (np.arange(P) - (P - 1) / 2)[:, None] / (P / 2)
K = np.tanh(-3 * yy) * np.ones((1, P)) + 0.25 * rng.standard_normal((P, P))
K /= np.abs(K).max()
FM = np.einsum("aibj,ij->ab", (IMG - IMG.mean()).reshape(G, P, G, P), K)
lim = np.abs(FM).max()

fig, ax = canvas(14.6, 5.0)
cy, TY = 2.35, 2.35 + 2.0


def gridlines(x0, y0, S, n, color=WHITE, lw=0.6):
    for k in range(n + 1):
        t = k * S / n
        line(ax, [x0 + t] * 2, [y0, y0 + S], color=color, lw=lw, z=2)
        line(ax, [x0, x0 + S], [y0 + t] * 2, color=color, lw=lw, z=2)


# --- image ---------------------------------------------------------------------
S, ix = 2.6, 0.3
iy = cy - S / 2
ax.imshow(IMG, cmap="gray", vmin=0, vmax=1, extent=(ix, ix + S, iy, iy + S), zorder=1,
          interpolation="nearest")
gridlines(ix, iy, S, G)
c = S / G
ax.add_patch(Rectangle((ix + pc * c, iy + S - (pr + 1) * c), c, c, fc="none", ec=GOLD, lw=2.6,
                       zorder=4))
label(ax, ix + S / 2, TY, "image", size=BASE + 2)
label(ax, ix + S / 2, TY - 0.36, "window = one patch", color=GOLD, size=SMALL + 1)
label(ax, ix + S / 2, iy - 0.26, r"$224 \times 224 \times C$", color=GREY, size=SMALL)

label(ax, ix + S + 0.42, cy, r"$\star$", size=BASE + 3)

# --- kernel j (diverging) --------------------------------------------------------
KS, kx = 1.6, ix + S + 0.85
ky = cy - KS / 2
ax.imshow(K, cmap=DIVERGING, vmin=-1, vmax=1, extent=(kx, kx + KS, ky, ky + KS), zorder=1,
          interpolation="nearest")
gridlines(kx, ky, KS, P, color="#9a9a9a", lw=0.3)
ax.add_patch(Rectangle((kx, ky), KS, KS, fc="none", ec=BLUE, lw=2.2, zorder=4))
label(ax, kx + KS / 2, TY, "kernel", size=BASE + 2)
label(ax, kx + KS / 2, TY - 0.36, r"$j$-th of $d$", color=BLUE, size=SMALL + 1)
label(ax, kx + KS / 2, ky - 0.26, r"$P \times P \times C$", color=GREY, size=SMALL)
label(ax, kx + KS / 2, ky - 0.54, r"stride $P = 16$", color=GREY, size=SMALL)

label(ax, kx + KS + 0.42, cy, r"$=$", size=BASE + 8)

# --- feature map j (data: greyscale) ----------------------------------------------
FS, fx = 2.2, kx + KS + 0.85
fy = cy - FS / 2
# the feature map is data: greyscale, normalised by its max |v|, g = 0.72 - 0.20 v (0.52 .. 0.92):
# negatives lighter, positives darker (2026-11-25, softened)
FG = 0.72 - 0.20 * np.clip(FM / lim, -1, 1)
ax.imshow(np.dstack([FG] * 3), extent=(fx, fx + FS, fy, fy + FS),
          zorder=1, interpolation="nearest")
gridlines(fx, fy, FS, G, color="#9a9a9a", lw=0.4)
fc_ = FS / G
ax.add_patch(Rectangle((fx + pc * fc_, fy + FS - (pr + 1) * fc_), fc_, fc_, fc="none", ec=GOLD,
                       lw=2.4, zorder=4))
label(ax, fx + FS / 2, TY, "feature map", size=BASE + 2)
label(ax, fx + FS / 2, TY - 0.36, r"channel $j$", color=BLUE, size=SMALL + 1)
label(ax, fx + FS / 2, fy - 0.24, "(pre-activation)", color=RULE, size=TINY)
label(ax, fx + FS / 2, fy - 0.52, r"$14 \times 14$", color=GREY, size=SMALL)

# --- reshape into tokens -----------------------------------------------------------
ax_ = fx + FS + 0.2
arrow(ax, (ax_, cy), (ax_ + 1.5, cy))
label(ax, ax_ + 0.75, cy + 0.26, r"all $d$ kernels", color=GREY, size=SMALL)
label(ax, ax_ + 0.75, cy - 0.26, "flatten grid", color=GREY, size=SMALL)

rows, cols, cell = 9, 7, 0.19
tx = ax_ + 1.75
ty = cy - rows * cell / 2
grid(ax, tx, ty, rows, cols, cell)
j = 2
ax.add_patch(Rectangle((tx + j * cell, ty), cell, rows * cell, fc="#c4c4c4", ec=BLUE,
                       lw=1.6, zorder=3))
ax.add_patch(Rectangle((tx + j * cell, ty + (rows - 1 - 3) * cell), cell, cell, fc=tint(GOLD, 0.6),
                       ec=GOLD, lw=1.8, zorder=4))
tw = cols * cell
label(ax, tx + tw / 2, TY, r"patch tokens  $\mathbf{X}_p\mathbf{E}$", size=BASE + 2)
label(ax, tx + tw / 2, TY - 0.36, r"column $j$", color=BLUE, size=SMALL + 1)
label(ax, tx + tw / 2, ty - 0.26, r"$n \times d$", color=GREY, size=SMALL)
label(ax, tx + tw / 2, ty - 0.54, r"$196 \times d$", color=GREY, size=SMALL)

save(fig, "vit_patch_conv")
