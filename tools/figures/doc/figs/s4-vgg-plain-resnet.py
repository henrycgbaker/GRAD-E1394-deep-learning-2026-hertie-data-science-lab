"""s4-vgg-plain-resnet: VGG-19, a plain 34-layer network and its residual twin (after He et al. 2016, Fig. 3).
One bar = one weight layer; shade = number of channels (64 / 128 / 256 / 512); grey ticks = pooling;
plum = fully connected. Residual: an identity shortcut (solid) round every pair of 3x3 convs,
a projection shortcut (dotted) where the channel count doubles."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import FancyArrowPatch
from s34_common import Canvas, rect, tint, BLUE, PLUM, TERRA, MUTED, EDGE, OUT

SHADE = {64: tint(BLUE, 0.25), 128: tint(BLUE, 0.5), 256: tint(BLUE, 0.78), 512: "#3d5f7d"}
POOL = "#a0a4aa"
BW, BH, G = 26, 96, 9                  # bar width, height, gap

vgg = ([64] * 2 + ["p"] + [128] * 2 + ["p"] + [256] * 4 + ["p"] + [512] * 4 + ["p"] + [512] * 4 + ["p"]
       + ["fc"] * 3)
plain = [64, "p"] + [64] * 6 + [128] * 8 + [256] * 12 + [512] * 6 + ["p", "fc"]

c = Canvas(1600, 900)
X0 = 330


def row(seq, y, skips=False):
    x = X0
    pos = []
    for item in seq:
        if item == "p":
            rect(c, x, y + BH * 0.25, 10, BH * 0.5, fc=POOL, ec=POOL, lw=1, z=3)
            x += 10 + G
            pos.append(None)
            continue
        if item == "fc":
            rect(c, x, y + 10, BW, BH - 20, fc=tint(PLUM, 0.5), ec=PLUM, lw=2.2, z=3)
        else:
            rect(c, x, y, BW, BH, fc=SHADE[item], ec="white", lw=1.2, z=3)
        pos.append((x + BW / 2, item))
        x += BW + G
    if skips:
        convs = [p for p in pos if p is not None and p[1] != "fc"][1:]   # skip the 7x7 stem
        for k in range(0, len(convs) - 1, 2):
            proj = k > 0 and convs[k][1] != convs[k - 1][1]              # channels double: 1x1 projection
            c.ax.add_patch(FancyArrowPatch((convs[k][0] - BW / 2, y - 4), (convs[k + 1][0] + BW / 2, y - 4),
                                           arrowstyle="-|>", mutation_scale=18, lw=3.0, color=TERRA,
                                           ls=(0, (1.2, 1.2)) if proj else "-", shrinkA=0, shrinkB=0,
                                           connectionstyle="arc3,rad=-0.55", zorder=4))
    return x


row(vgg, 90)
row(plain, 330)
row(plain, 620, skips=True)
for y, name, sub in [(90, r"\mathrm{VGG\text{-}19}", r"19\ \mathrm{layers}"),
                     (330, r"\mathrm{plain}", r"34\ \mathrm{layers}"),
                     (620, r"\mathrm{residual}", r"34\ \mathrm{layers}")]:
    c.text(40, y + BH / 2 - 28, f"${name}$", fs=32, ha="left")
    c.text(40, y + BH / 2 + 32, f"${sub}$", fs=24, color=MUTED, ha="left")
# legend
x, y = 40, 820
for col, s in [(SHADE[64], "64"), (SHADE[128], "128"), (SHADE[256], "256"), (SHADE[512], "512")]:
    rect(c, x, y - 18, 36, 36, fc=col, ec="white", lw=1)
    c.text(x + 48, y, f"${s}$", fs=24, color=MUTED, ha="left")
    x += 48 + 18 * len(s) + 40
rect(c, x, y - 18, 36, 36, fc=tint(PLUM, 0.5), ec=PLUM, lw=2)
c.text(x + 48, y, r"$\mathrm{dense}$", fs=24, color=MUTED, ha="left")
x += 190
rect(c, x + 13, y - 18, 10, 36, fc=POOL, ec=POOL, lw=1)
c.text(x + 48, y, r"$\mathrm{pool}$", fs=24, color=MUTED, ha="left")
x += 160
c.ax.plot([x, x + 60], [y, y], color=TERRA, lw=3.4)
c.text(x + 72, y, r"$\mathrm{identity}$", fs=24, color=MUTED, ha="left")
x += 270
c.ax.plot([x, x + 60], [y, y], color=TERRA, lw=3.4, ls=(0, (1.2, 1.2)))
c.text(x + 72, y, r"$\mathrm{projection}$", fs=24, color=MUTED, ha="left")
c.save("s4-vgg-plain-resnet", OUT)
