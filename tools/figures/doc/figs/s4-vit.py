"""s4-vit: the Vision Transformer. A C x H x W image is cut into P x P patches (9 here), each mapped by
one shared linear map W to a D-number token; position embeddings are added and a learned [CLS]
token is prepended; a transformer encoder lets every token attend to every other; the [CLS] output
goes to an MLP head that gives y-hat. The toy image (sky, sun, house, grass) is drawn in code."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Polygon
from s34_common import (Canvas, rect, box, harrow, tint, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE, MUTED,
                        EDGE, ARROW_DARK, OUT)

SKY, GRASS, SUN, WALL, ROOF, DOOR = tint(BLUE, 0.3), tint(SAGE, 0.65), OCHRE, tint(TERRA, 0.55), TERRA, "#7a5a44"


def scene(c, x0, y0, S, clip=None):
    """The toy image on [x0, x0+S] x [y0, y0+S]; clip = (r, q) draws only patch (r, q) of a 3x3 grid,
    rescaled to fill the square."""
    if clip is None:
        X, Y, s = x0, y0, S
    else:
        r, q = clip
        s = 3 * S
        X, Y = x0 - q * S, y0 - r * S
    arts = []
    arts.append(rect(c, X, Y, s, s * 0.62, fc=SKY, ec="none", lw=0, z=2))
    arts.append(rect(c, X, Y + s * 0.62, s, s * 0.38, fc=GRASS, ec="none", lw=0, z=2))
    c.ax.add_patch(Circle((X + 0.83 * s, Y + 0.16 * s), 0.07 * s, fc=SUN, ec="none", zorder=3))
    rect(c, X + 0.36 * s, Y + 0.44 * s, 0.28 * s, 0.26 * s, fc=WALL, ec="none", lw=0, z=3)
    c.ax.add_patch(Polygon([(X + 0.32 * s, Y + 0.45 * s), (X + 0.5 * s, Y + 0.3 * s), (X + 0.68 * s, Y + 0.45 * s)],
                           fc=ROOF, ec="none", zorder=4))
    rect(c, X + 0.47 * s, Y + 0.57 * s, 0.07 * s, 0.13 * s, fc=DOOR, ec="none", lw=0, z=4)


def clipped(c, x0, y0, S, rq):
    """Draw patch rq of the scene into the square (x0, y0, S) and clip everything to it."""
    n0 = len(c.ax.patches)
    scene(c, x0, y0, S, clip=rq)
    clip_rect = rect(c, x0, y0, S, S, fc="none", ec="none", lw=0, z=0)
    from matplotlib.patches import Rectangle
    cr = Rectangle((x0, y0), S, S, transform=c.ax.transData)
    for p in c.ax.patches[n0:]:
        p.set_clip_path(cr)
    rect(c, x0, y0, S, S, fc="none", ec=EDGE, lw=2.2, z=6)


c = Canvas(2300, 1560)
# the image, 3x3 patches
IS, IX, IY = 420, 60, 120
scene(c, IX, IY, IS)
for k in (1, 2):
    c.ax.plot([IX + k * IS / 3] * 2, [IY, IY + IS], color="white", lw=5, zorder=6)
    c.ax.plot([IX, IX + IS], [IY + k * IS / 3] * 2, color="white", lw=5, zorder=6)
rect(c, IX, IY, IS, IS, fc="none", ec=EDGE, lw=3, z=7)
c.text(IX + IS / 2, IY + IS + 50, r"$C \times H \times W$", fs=30)
for k in range(9):
    r, q = divmod(k, 3)
    c.text(IX + (q + 0.14) * IS / 3, IY + (r + 0.16) * IS / 3, rf"${k + 1}$", fs=20, color=EDGE, z=8)
# patch row
PS = 110
xs = [730 + k * 150 for k in range(10)]          # xs[0] is the [CLS] column
YP, YT, YE0, YE1, YO = 140, 420, 620, 920, 1060
harrow(c, (IX + IS + 30, YP + PS / 2), (xs[1] - PS / 2 - 30, YP + PS / 2), color=ARROW_DARK, lw=3.4, head=26)
for k in range(9):
    x = xs[k + 1]
    clipped(c, x - PS / 2, YP, PS, divmod(k, 3))
    c.text(x, YP + PS + 30, rf"${k + 1}$", fs=22, color=MUTED)
    harrow(c, (x, YP + PS + 55), (x, YT - 10), color=BLUE, lw=3.6, head=24)
c.text(xs[9] + 110, (YP + PS + YT) / 2, r"$W$", fs=36, color=BLUE, ha="left")
# tokens
TW, TH = 96, 130
for k, x in enumerate(xs):
    col = PLUM if k == 0 else OCHRE
    box(c, x - TW / 2, YT, TW, TH, fc=tint(col, 0.3), ec=col, lw=3.4)
    if k:
        c.text(x, YT + TH - 26, r"$+p_{%d}$" % k, fs=19, color=MUTED)
    harrow(c, (x, YT + TH + 8), (x, YE0 - 8), color=ARROW_DARK, lw=3.0, head=22)
c.text(xs[0], YT - 40, r"$\mathrm{[CLS]}$", fs=24, color=PLUM)
c.text(xs[9] + 80, YT + TH / 2, r"$D$", fs=32, color=OCHRE, ha="left")
# encoder
box(c, xs[0] - 90, YE0, xs[9] - xs[0] + 180, YE1 - YE0, fc=tint(TEAL, 0.12), ec=TEAL, lw=4)
ya, yb = YE0 + 40, YE0 + 200
for a in xs:
    for b in xs:
        c.ax.plot([a, b], [ya, yb], color=TEAL, lw=1.1, alpha=0.55, zorder=3)
for x in xs:
    c.ax.plot([x, x], [ya, yb], "o", ms=8, color=TEAL, zorder=4)
c.text((xs[0] + xs[9]) / 2, YE1 - 45, r"$\mathrm{transformer\ encoder}$", fs=30, color=TEAL)
# outputs: only [CLS] is used
for k, x in enumerate(xs):
    harrow(c, (x, YE1 + 8), (x, YO - 8), color=ARROW_DARK if k == 0 else "#c4c4c4", lw=3.0, head=22)
    if k == 0:
        box(c, x - TW / 2, YO, TW, 100, fc=PLUM, ec=PLUM, lw=3.4)
    else:
        box(c, x - TW / 2, YO, TW, 100, fc="white", ec="#c4c4c4", lw=2.4, ls=(0, (3, 2)))
# MLP head
harrow(c, (xs[0], YO + 108), (xs[0], 1290 - 8), color=PLUM, lw=3.6, head=26)
box(c, xs[0] - 110, 1290, 220, 110, fc=tint(PLUM, 0.3), ec=PLUM, lw=3.4)
c.text(xs[0], 1345, r"$\mathrm{MLP}$", fs=30, color=EDGE)
harrow(c, (xs[0] + 118, 1345), (xs[0] + 330, 1345), color=ARROW_DARK, lw=3.4, head=26)
c.text(xs[0] + 360, 1345, r"$\hat{y}$", fs=40, ha="left")
c.save("s4-vit", OUT)
