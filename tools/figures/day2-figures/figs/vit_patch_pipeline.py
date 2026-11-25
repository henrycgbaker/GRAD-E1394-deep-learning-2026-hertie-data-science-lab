"""S6.? ViTs · A vision transformer reads an image as a sequence of patch tokens.
Redraw of the old widget: 224 x 224 image -> 14 x 14 grid of 16 x 16 patches -> each patch
flattened (1 x 768, row vector) -> linear layer E -> n = 196 tokens of width d, plus [CLS]
and position embeddings -> the same transformer encoder used for text (x N) -> y-hat from [CLS].
Image grey; the one patch the figure follows is GOLD (the selection); E is BLUE (weights);
the encoder is TEAL (attention)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.patches import Rectangle
from dlstyle import *


def scene(size=224):
    """A synthetic greyscale 'photo' (values 0..1): sky gradient, sun, hills, a house."""
    y, x = np.mgrid[0:size, 0:size] / size
    img = 0.78 - 0.25 * y                                   # sky, lighter at the top
    img = np.where((x - 0.74) ** 2 + (y - 0.24) ** 2 < 0.012, 0.95, img)   # sun
    hill = 0.62 + 0.08 * np.sin(6 * x + 0.5)
    img = np.where(y > hill, 0.42 + 0.12 * (y - hill), img)  # hills
    house = (x > 0.18) & (x < 0.42) & (y > 0.50) & (y < 0.74)
    img = np.where(house, 0.28, img)
    roof = (y < 0.50) & (y > 0.36) & (np.abs(x - 0.30) < (y - 0.36) * 1.0)
    img = np.where(roof, 0.18, img)
    door = (x > 0.27) & (x < 0.33) & (y > 0.62) & (y < 0.74)
    return np.where(door, 0.60, img)


IMG = scene()
P, G = 16, 14                    # patch size, patches per side
pr, pc = 5, 3                    # the patch the figure follows (row, col)

fig, ax = canvas(15.9, 4.6)
cy = 2.35

# --- image with the patch grid ------------------------------------------------------
S, ix, iy = 2.6, 0.3, cy - 1.3
ax.imshow(IMG, cmap="gray", vmin=0, vmax=1, extent=(ix, ix + S, iy, iy + S), zorder=1,
          interpolation="nearest")
for k in range(G + 1):
    t = k * S / G
    line(ax, [ix + t, ix + t], [iy, iy + S], color=WHITE, lw=0.6, z=2)
    line(ax, [ix, ix + S], [iy + t, iy + t], color=WHITE, lw=0.6, z=2)
c = S / G
ax.add_patch(Rectangle((ix + pc * c, iy + S - (pr + 1) * c), c, c, fc="none", ec=GOLD,
                       lw=2.6, zorder=4))
TY = cy + 1.62                   # one baseline for every title
label(ax, ix + S / 2, TY, "image", size=BASE + 2)
label(ax, ix + S / 2, iy - 0.26, r"$224 \times 224 \times 3$", color=GREY, size=SMALL)
label(ax, ix + S / 2, iy - 0.56, r"$14 \times 14$ patches", color=GREY, size=SMALL)

# --- one patch, zoomed --------------------------------------------------------------
zx, zS = 3.55, 1.25
patch = IMG[pr * P:(pr + 1) * P, pc * P:(pc + 1) * P]
ax.imshow(patch, cmap="gray", vmin=0, vmax=1, extent=(zx, zx + zS, cy - zS / 2, cy + zS / 2),
          zorder=1, interpolation="nearest")
ax.add_patch(Rectangle((zx, cy - zS / 2), zS, zS, fc="none", ec=GOLD, lw=2.6, zorder=3))
line(ax, [ix + (pc + 1) * c, zx], [iy + S - pr * c, cy + zS / 2], color=GOLD, lw=1.0, ls=(0, (3, 2)))
line(ax, [ix + (pc + 1) * c, zx], [iy + S - (pr + 1) * c, cy - zS / 2], color=GOLD, lw=1.0, ls=(0, (3, 2)))
label(ax, zx + zS / 2, TY, r"patch $i$", size=BASE + 2)
label(ax, zx + zS / 2, cy - zS / 2 - 0.26, r"$P \times P \times C$", color=GREY, size=SMALL)
label(ax, zx + zS / 2, cy - zS / 2 - 0.54, r"$16 \times 16 \times 3$", color=GREY, size=SMALL)

arrow(ax, (zx + zS + 0.12, cy), (zx + zS + 0.72, cy))
label(ax, zx + zS + 0.42, cy + 0.24, "flatten", color=GREY, size=SMALL)

# --- patch matrix X_p (n x P^2 C), the followed patch is one row ---------------------
rows, cols, cell = 8, 9, 0.17
mx = 5.6
my = cy - rows * cell / 2
grid(ax, mx, my, rows, cols, cell)
k = 2                                                     # the GOLD row
ax.add_patch(Rectangle((mx, my + (rows - 1 - k) * cell), cols * cell, cell,
                       fc=tint(GOLD, 0.45), ec=GOLD, lw=1.6, zorder=3))
mw = cols * cell
label(ax, mx + mw / 2, TY, r"patches  $\mathbf{X}_p$", size=BASE + 2)
label(ax, mx + mw / 2, TY - 0.36, r"$\mathbf{x}_p^{(i)}$", color=GOLD, size=SMALL + 1)
label(ax, mx + mw / 2, my - 0.26, r"$n \times P^2 C$", color=GREY, size=SMALL)
label(ax, mx + mw / 2, my - 0.54, r"$196 \times 768$", color=GREY, size=SMALL)

# --- linear layer E (BLUE) ----------------------------------------------------------
ex = mx + mw + 0.35
arrow(ax, (ex, cy), (ex + 1.6, cy))
accent_box(ax, ex + 0.8, cy + 0.55, 1.35, 0.5, r"$\mathbf{X}_p \mathbf{E}$", color=BLUE,
           size=BASE + 1, lw=1.8)
label(ax, ex + 0.8, cy - 0.28, r"$\mathbf{E}$: $768 \times d$", color=GREY, size=SMALL)
label(ax, ex + 0.8, cy - 0.56, "linear layer", color=GREY, size=SMALL)

# --- token matrix Z_0: [CLS] row + n patch tokens, + positions -----------------------
tx = ex + 1.85
trows, tcols = 9, 6
ty = cy - trows * cell / 2
grid(ax, tx, ty, trows, tcols, cell)
ax.add_patch(Rectangle((tx, ty + (trows - 1) * cell), tcols * cell, cell,
                       fc=tint(PURPLE, 0.4), ec=PURPLE, lw=1.6, zorder=3))
ax.add_patch(Rectangle((tx, ty + (trows - 1 - (k + 1)) * cell), tcols * cell, cell,
                       fc=tint(GOLD, 0.45), ec=GOLD, lw=1.6, zorder=3))
tw = tcols * cell
label(ax, tx + 6 * cell + 0.1, ty + (trows - 0.5) * cell, "[CLS]", color=PURPLE, size=SMALL, ha="left")
label(ax, tx + tw / 2, TY, r"tokens  $\mathbf{X}$", size=BASE + 2)
label(ax, tx + tw / 2, TY - 0.36, r"+ positions", color=GREY, size=SMALL + 1)
label(ax, tx + tw / 2, ty - 0.26, r"$(n{+}1) \times d$", color=GREY, size=SMALL)
label(ax, tx + tw / 2, ty - 0.54, r"$197 \times d$", color=GREY, size=SMALL)

# --- encoder (TEAL) and output ------------------------------------------------------
bx = tx + tw + 0.75
arrow(ax, (bx - 0.2, cy), (bx + 0.5, cy))
bw, bh = 2.3, 1.15
ecx = bx + 0.5 + bw / 2
accent_box(ax, ecx, cy, bw, bh, "", color=TEAL, lw=2.6)
label(ax, ecx, cy + 0.2, "transformer encoder", size=BASE + 1)
label(ax, ecx, cy - 0.2, "same as for text", color=GREY, size=SMALL)
bracket(ax, ecx + bw / 2 + 0.12, cy - bh / 2, cy + bh / 2, side="right", color="#5a5a5a",
        lw=2.0, size=BASE + 2)
label(ax, ecx + bw / 2 + 0.55, cy, r"$\times N$", color="#5a5a5a", size=BASE + 2)
ox = ecx + bw / 2 + 0.95
arrow(ax, (ox, cy), (ox + 0.55, cy))
label(ax, ox + 0.85, cy + 0.02, r"$\hat{y}$", size=BASE + 6)
label(ax, ox + 0.85, cy - 0.42, "from [CLS]", color=GREY, size=SMALL)

save(fig, "vit_patch_pipeline")
