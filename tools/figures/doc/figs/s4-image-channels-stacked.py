"""s4-image-channels-stacked: the tile and its three channels drawn as a STACK (B at the back, G, R in front, each
offset up and to the right) so the image reads as a 3-D block (C, H, W). Each channel keeps its own tint and frame
colour; the depth (C), height (H) and width (W) are marked along the stack's edges. Same tile as s4-image-channels."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from s34_common import Canvas, rect, tint, harrow, BLUE, TERRA, SAGE, MUTED, TEXT, OUT

TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
c = Canvas(1950, 1060)
S = 470
Y0 = 330
# the colour tile
c.ax.imshow(TILE, extent=(60, 60 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
rect(c, 60, Y0, S, S, fc="none", lw=2.5, z=3)
c.text(60 + S / 2, Y0 - 45, r"$\mathrm{image}$", fs=30)
c.text(60 + S / 2, Y0 + S + 55, r"$X$", fs=34)
harrow(c, (60 + S + 40, Y0 + S / 2), (780, Y0 + S / 2), lw=4)
c.text((60 + S + 780) / 2, Y0 + S / 2 - 45, r"$\mathrm{split}$", fs=26, color=MUTED)
# the stack: back to front B, G, R
D = 120                                    # offset between sheets (up-right)
X1 = 900
chans = [("B", BLUE, 2), ("G", SAGE, 1), ("R", TERRA, 0)]
for k, (name, col, i) in enumerate(chans):
    off = (2 - k) * D
    x, y = X1 + off, Y0 - off
    cm = LinearSegmentedColormap.from_list(name, ["#111111", tint(col, 0.9), "white"])
    c.ax.imshow(TILE[:, :, i], cmap=cm, vmin=0, vmax=255, extent=(x, x + S, y + S, y), zorder=2 + 3 * k,
                interpolation="nearest")
    rect(c, x, y, S, S, fc="none", ec=col, lw=6, z=3 + 3 * k)
    c.text(x + S + 22, y + S - 55, rf"$\mathrm{{{name}}}$", fs=36, color=col, ha="left")
# dimension marks
xf, yf = X1, Y0                            # front sheet top-left
# W along the bottom of the front sheet
c.ax.annotate("", xy=(xf + S, yf + S + 40), xytext=(xf, yf + S + 40),
              arrowprops=dict(arrowstyle="<->", color=MUTED, lw=2.5))
c.text(xf + S / 2, yf + S + 85, r"$W = 64$", fs=28, color=MUTED)
# H along the left of the front sheet
c.ax.annotate("", xy=(xf - 40, yf + S), xytext=(xf - 40, yf),
              arrowprops=dict(arrowstyle="<->", color=MUTED, lw=2.5))
c.text(xf - 80, yf + S / 2, r"$H = 64$", fs=28, color=MUTED, rotation=90)
# C along the top-left diagonal of the stack
c.ax.annotate("", xy=(xf + 2 * D - 25, yf - 2 * D - 25), xytext=(xf - 25, yf - 25),
              arrowprops=dict(arrowstyle="<->", color=MUTED, lw=2.5), zorder=30)
c.text(xf + D - 60, yf - D - 60, r"$C = 3$", fs=28, color=MUTED, ha="right")
c.text(xf + S / 2 + D, yf + S + 150, r"$X:\ (C, H, W) = (3, 64, 64)$", fs=32)
c.save("s4-image-channels-stacked", OUT)
