"""s4-tiles-to-matrix-v3: as v2, titled "input matrix: N x d", and only 4 x 12,288 under X, with a gap.
v2 note: as s4-tiles-to-matrix, with N x d under X and 4 x 12,288 on the line below.
v1 note: s4-tiles-to-matrix: N tiles, each flattened to one row, stacked into the input matrix X (N x 12,288).
One column (the same pixel in every image) is outlined: to the MLP a pixel is just a column index."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from s34_common import Canvas, rect, harrow, tint, BLUE, TERRA, SAGE, OCHRE, MUTED, TEXT, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
names = ["highway", "river", "residential", "forest"]
tiles = [np.array(Image.open(f"{OUT}/s4-eurosat-{n}-1.jpg").convert("RGB")) for n in names]
N = len(tiles)
c = Canvas(3080, 1330)
S, X0, Y0, GAP = 190, 80, 150, 60
R0, L, H = X0 + S + 300, 2160, S
seg = L / 3
pj = 5 * 64 + 7                                   # pixel (row 5, col 7) of the red channel
for n, TILE in enumerate(tiles):
    y = Y0 + n * (S + GAP)
    c.ax.imshow(TILE, extent=(X0, X0 + S, y + S, y), zorder=2, interpolation="nearest")
    rect(c, X0, y, S, S, fc="none", lw=2.5, z=3)
    c.text(X0 - 10 + S / 2, y + S + 26, T(names[n]), fs=18, color=MUTED)
    mid = y + S / 2
    harrow(c, (X0 + S + 40, mid), (R0 - 40, mid), lw=3.5)
    if n == 0:
        c.text((X0 + S + R0) / 2, mid - 48, T("flatten"), fs=26)
    hh = 54                                        # each row drawn as a strip
    for k, col in enumerate((TERRA, SAGE, BLUE)):
        v = TILE[:, :, k].reshape(1, -1) / 255.0
        cm = LinearSegmentedColormap.from_list(str(k), ["#111111", tint(col, 0.9), "white"])
        c.ax.imshow(v, cmap=cm, vmin=0, vmax=1, aspect="auto",
                    extent=(R0 + k * seg, R0 + (k + 1) * seg, mid + hh / 2, mid - hh / 2), zorder=2, interpolation="nearest")
    rect(c, R0, mid - hh / 2, L, hh, fc="none", lw=2, z=3)
    c.text(R0 + L + 70, mid, rf"$x_{n + 1}$", fs=32)
# bracket round the stacked rows = the matrix
top, bot = Y0 + S / 2 - 27 - 30, Y0 + (N - 1) * (S + GAP) + S / 2 + 27 + 30
for xb, d in ((R0 - 22, 1), (R0 + L + 22, -1)):
    c.ax.plot([xb + d * 18, xb, xb, xb + d * 18], [top, top, bot, bot], color=TEXT, lw=3, zorder=4)
# one column: the same pixel in every image
px = R0 + (pj + 0.5) * seg / 4096
c.ax.plot([px, px], [top + 8, bot - 8], color=OCHRE, lw=5, zorder=5, alpha=0.9)
c.text(R0 + L / 2, Y0 - 70, r"$\mathrm{input\ matrix}:\ N \times d$", fs=32)
c.text(R0 + L / 2, bot + 70, r"$X$", fs=38)
c.text(R0 + L / 2, bot + 165, r"$4 \times 12{,}288$", fs=26, color=MUTED)
c.save("s4-tiles-to-matrix-v3", OUT)
