"""s4-units-conv-v8: 6 inputs / 4 units, to match the FC figure's 4 units.
v7 note: s4-units-conv-v8: v6 back at 7 inputs / 5 units (as in v4).
v6 note: s4-units-conv-v6: the conv units of s4-units-v5 with a kernel of three DIFFERENT weights (-1, +2, +0.5), so each
unit's three edges differ (medium dashed, thick solid, thin solid) and the same pattern repeats at every position.
Also an animation (s4-units-conv-v8-anim.gif, frames -1..-3): one position at a time, the others greyed out.
v5 note: s4-units-v5: writes s4-units-fc-v4 and s4-units-conv-v5. Smaller (5 inputs; FC 3 units, conv 3 units) so the wiring
reads at a glance. Every weight edge is the same blue; thickness = strength |w|, line style = sign (solid +, dashed -).
FC: 15 different weights. Conv: the kernel (-1, +2, -1) -> thin dashed, thick solid, thin dashed, repeated at every
position; one shared b. Small key bottom-left."""
from s4_web_common import *
from matplotlib.patches import FancyArrowPatch

ACT = "#b3302f"
n = 6
R = 50
XS = [295 + i * 230 for i in range(n)]
YI, YH = 780, 360
LW = lambda a: 1.0 + 8.0 * a   # noqa: E731


LG = "#d4d4d4"


def edge(c, p, q, w, col=None):
    col = col or BLUE
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    a, b = p + d * (R + 6), q - d * (R + 10)
    lw = LW(abs(w))
    hl = 16 + 14 * abs(w)
    ls = "-" if w > 0 else (0, (2.2, 1.6))
    c.ax.plot([a[0], (b - d * hl * 0.8)[0]], [a[1], (b - d * hl * 0.8)[1]], color=col, lw=lw, ls=ls,
              solid_capstyle="butt", dash_capstyle="butt", zorder=2)
    c.ax.add_patch(FancyArrowPatch(b - d * hl, b, arrowstyle="-|>", mutation_scale=hl, lw=0, color=col, zorder=3))


def inputs(c, on=None):
    for i, x in enumerate(XS):
        g = on is not None and i not in on
        c.node((x, YI), r=R, label=rf"$x_{i + 1}$", fs=30, ec=LG if g else EDGE, label_color=LG if g else TEXT)
    c.text(XS[-1] + 120, YI, T("inputs"), fs=26, color=MUTED, ha="left")


def units(c, HX, BL, on=None):
    for j, hx in enumerate(HX):
        g = on is not None and j != on
        c.node((hx, YH), r=R, icon="relu", icon_color=LG if g else ACT, ec=LG if g else EDGE)
        c.text(hx + 62, YH - 62, rf"$h_{j + 1}$", fs=28, ha="left", color=LG if g else TEXT)
        b0 = (hx - 105, YH - 105)
        bc = LG if g else BLUE
        c.arrow(b0, (hx, YH), 0, R, color=bc, lw=3.0, head=16)
        c.ax.plot([b0[0]], [b0[1]], "o", ms=9, color=bc)
        c.text(b0[0] - 6, b0[1] - 38, BL[j], fs=24, color=bc)
    c.text(XS[-1] + 120, YH, T("units"), fs=26, color=MUTED, ha="left")


def key(c, x, y):
    for k, (w, lab) in enumerate(((1.0, "strong +"), (0.25, "weak +"), (-0.6, "-"))):
        yy = y + k * 42
        edge(c, (x - R - 6, yy), (x + 150 + R + 10, yy), w)
        c.text(x + 175, yy, T(lab), fs=20, color=MUTED, ha="left")



kern = np.array([-1, 2, 0.5]) / 2
m = n - 2
WL = [r"$w_1$", r"$w_2$", r"$w_3$"]


def draw(on=None):
    c = Canvas(1960, 1050)
    for j in range(m):                                   # greyed positions first, underneath
        if on is None or j == on:
            continue
        for d in range(3):
            edge(c, (XS[j + d], YI), (XS[j + 1], YH), kern[d], col=LG)
    for j in range(m):                                   # active position (or all) in blue on top
        if on is not None and j != on:
            continue
        for d in range(3):
            edge(c, (XS[j + d], YI), (XS[j + 1], YH), kern[d])
    if on is not None:
        pass
    if on is not None:                                   # label the three weights of the active unit
        for d in range(3):
            p, q = np.array((XS[on + d], YI), float), np.array((XS[on + 1], YH), float)
            mid = p + 0.42 * (q - p)
            c.text(mid[0] + (-85 if d == 0 else 60 if d == 2 else 42), mid[1], WL[d], fs=28, color=BLUE)
    inputs(c, None if on is None else (on, on + 1, on + 2))
    units(c, [XS[j + 1] for j in range(m)], [r"$b$"] * m, on)
    yb = YH - 205
    x0, x1 = XS[1] - 70, XS[n - 2] + 110
    c.ax.plot([x0, x0, x1, x1], [yb + 18, yb, yb, yb + 18], color=TEXT, lw=2.4, zorder=6)
    c.ax.plot([(x0 + x1) / 2] * 2, [yb, yb - 18], color=TEXT, lw=2.4, zorder=6)
    c.text((x0 + x1) / 2, yb - 55, T("one kernel at 4 positions = one feature map"), fs=27)
    key(c, 80, 900)
    return c


draw().save("s4-units-conv-v8", OUT)
import io
from PIL import Image
import matplotlib.pyplot as plt
frames = []
for on in range(m):
    c = draw(on)
    c.save(f"s4-units-conv-v8-anim-{on + 1}", OUT)
for on in range(m):
    frames.append(Image.open(f"{OUT}/s4-units-conv-v8-anim-{on + 1}.png").convert("RGB"))
frames.append(Image.open(f"{OUT}/s4-units-conv-v8.png").convert("RGB"))
frames = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS).quantize(colors=64) for f in frames]
frames[0].save(f"{OUT}/s4-units-conv-v8-anim.gif", save_all=True, append_images=frames[1:], duration=[1400] * m + [2600],
               loop=0, optimize=True)
