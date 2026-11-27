"""S5 · Attention weights as a picture (constructed example). Rows: English output words;
columns: German source words; each cell is alpha_{t't}, and each row sums to 1 (a
softmax). Near-diagonal where word order matches, a jump at the verb (German puts
'lernen' at the end), and 'mochte' serving both 'would' and 'like'. TEAL scale
(attention); white = 0."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}
src = ["ich", r"m\"ochte", "Deutsch", "lernen", "."]
src_tex = [r"ich", r"möchte", r"Deutsch", r"lernen", r"."]
out = ["I", "would", "like", "to", "learn", "German", "."]
A = np.array([
    [0.85, 0.08, 0.03, 0.02, 0.02],
    [0.10, 0.78, 0.04, 0.06, 0.02],
    [0.05, 0.80, 0.05, 0.08, 0.02],
    [0.03, 0.25, 0.07, 0.62, 0.03],
    [0.02, 0.06, 0.10, 0.80, 0.02],
    [0.02, 0.04, 0.86, 0.06, 0.02],
    [0.02, 0.02, 0.03, 0.05, 0.88],
])
assert np.allclose(A.sum(1), 1)
cmap = LinearSegmentedColormap.from_list("teal_seq", [WHITE, TEAL])

fig, ax = canvas(7.4, 5.8)
x0, y0, cw, ch, g = 1.6, 0.2, 1.1, 0.68, 0.05
n_r, n_c = A.shape
for i in range(n_r):
    for j in range(n_c):
        v = A[i, j]
        x = x0 + j * cw
        y = y0 + (n_r - 1 - i) * ch
        ax.add_patch(Rectangle((x + g / 2, y + g / 2), cw - g, ch - g,
                               fc=cmap(0.06 + 0.94 * v), ec="none", zorder=2))
        ax.text(x + cw / 2, y + ch / 2, f"{v:.2f}", ha="center", va="center",
                fontsize=SMALL + 1, color=WHITE if v > 0.5 else GREY, zorder=3)
for j, w in enumerate(["ich", "mochte", "Deutsch", "lernen", "."]):
    s = r"m$\mathrm{\ddot{o}}$chte" if w == "mochte" else w
    ax.text(x0 + j * cw + cw / 2, y0 + n_r * ch + 0.22, s, ha="center", va="center",
            fontsize=BASE, color=GREY, **ITAL)
for i, w in enumerate(out):
    ax.text(x0 - 0.15, y0 + (n_r - 1 - i) * ch + ch / 2, w, ha="right", va="center",
            fontsize=BASE, **ITAL)
label(ax, x0 + n_c * cw / 2, y0 + n_r * ch + 0.62, "source (German)", color=GREY,
      size=SMALL)
ax.text(0.15, y0 + n_r * ch / 2, "output (English)", rotation=90, ha="center",
        va="center", fontsize=SMALL, color=GREY)

save(fig, "s5_attention_heatmap")
