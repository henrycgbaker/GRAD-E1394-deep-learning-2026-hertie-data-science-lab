"""s4-tile-to-row-v3: as v2 with the title "one row: 1 x d" and more space before d = 12,288.
v2 note: as s4-tile-to-row, with "intensity values" in place of "numbers" and a line d = 12,288 under x.
v1 note: the bridge from X (a 3 x 64 x 64 tile) to x (one row of 12,288 numbers), in the style of
s4-shuffled-pair. The row is drawn in full; its three stretches are the R, G and B channels (x = X.flatten())."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from s34_common import Canvas, rect, harrow, tint, BLUE, TERRA, SAGE, MUTED, TEXT, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
c = Canvas(3080, 920)
S, X0, Y0 = 520, 60, 120
c.ax.imshow(TILE, extent=(X0, X0 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
rect(c, X0, Y0, S, S, fc="none", lw=2.5, z=3)
c.text(X0 + S / 2, Y0 - 50, T("image"), fs=32)
c.text(X0 + S / 2, Y0 + S + 55, r"$X$", fs=38)
c.text(X0 + S / 2, Y0 + S + 112, r"$3 \times 64 \times 64$", fs=24, color=MUTED)
mid = Y0 + S / 2
a1, a2 = X0 + S + 30, X0 + S + 230
harrow(c, (a1, mid), (a2, mid), lw=4)
c.text((a1 + a2) / 2, mid - 42, T("flatten"), fs=28)
# the row: 12,288 numbers, R stretch then G then B, each shaded in its channel colour
R0, L, H = a2 + 40, 2160, 46
seg = L / 3
for k, col in enumerate((TERRA, SAGE, BLUE)):
    v = TILE[:, :, k].reshape(1, -1) / 255.0
    cm = LinearSegmentedColormap.from_list(str(k), ["#111111", tint(col, 0.9), "white"])
    c.ax.imshow(v, cmap=cm, vmin=0, vmax=1, aspect="auto", extent=(R0 + k * seg, R0 + (k + 1) * seg, mid + H / 2, mid - H / 2),
                zorder=2, interpolation="nearest")
    c.ax.plot([R0 + k * seg + 6, R0 + (k + 1) * seg - 6], [mid + H / 2 + 22] * 2, color=col, lw=3, zorder=4)
    c.text(R0 + (k + .5) * seg, mid + H / 2 + 58, T(f"channel {"RGB"[k]}: 4{{,}}096 intensity values"), fs=22, color=col)
rect(c, R0, mid - H / 2, L, H, fc="none", lw=2.5, z=3)
c.text(R0 + L / 2, mid - H / 2 - 50, r"$\mathrm{one\ row}:\ 1 \times d$", fs=32)
c.text(R0 + L / 2, mid + H / 2 + 125, r"$x$", fs=38)
c.text(R0 + L / 2, mid + H / 2 + 182, r"$1 \times 12{,}288$", fs=24, color=MUTED)
c.text(R0 + L / 2, mid + H / 2 + 285, r"$d = 12{,}288$", fs=28)
c.save("s4-tile-to-row-v3", OUT)
