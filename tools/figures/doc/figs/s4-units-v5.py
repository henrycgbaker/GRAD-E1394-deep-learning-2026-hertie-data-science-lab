"""s4-units-v5: writes s4-units-fc-v4 and s4-units-conv-v5. Smaller (5 inputs; FC 3 units, conv 3 units) so the wiring
reads at a glance. Every weight edge is the same blue; thickness = strength |w|, line style = sign (solid +, dashed -).
FC: 15 different weights. Conv: the kernel (-1, +2, -1) -> thin dashed, thick solid, thin dashed, repeated at every
position; one shared b. Small key bottom-left."""
from s4_web_common import *
from matplotlib.patches import FancyArrowPatch

ACT = "#b3302f"
n = 5
R = 50
XS = [260 + i * 300 for i in range(n)]
YI, YH = 780, 360
LW = lambda a: 1.0 + 8.0 * a   # noqa: E731


def edge(c, p, q, w):
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    a, b = p + d * (R + 6), q - d * (R + 10)
    lw = LW(abs(w))
    hl = 16 + 14 * abs(w)
    ls = "-" if w > 0 else (0, (2.2, 1.6))
    c.ax.plot([a[0], (b - d * hl * 0.8)[0]], [a[1], (b - d * hl * 0.8)[1]], color=BLUE, lw=lw, ls=ls,
              solid_capstyle="butt", dash_capstyle="butt", zorder=2)
    c.ax.add_patch(FancyArrowPatch(b - d * hl, b, arrowstyle="-|>", mutation_scale=hl, lw=0, color=BLUE, zorder=3))


def inputs(c):
    for i, x in enumerate(XS):
        c.node((x, YI), r=R, label=rf"$x_{i + 1}$", fs=30)
    c.text(XS[-1] + 120, YI, T("inputs"), fs=26, color=MUTED, ha="left")


def units(c, HX, BL):
    for j, hx in enumerate(HX):
        c.node((hx, YH), r=R, icon="relu", icon_color=ACT)
        c.text(hx + 62, YH - 62, rf"$h_{j + 1}$", fs=28, ha="left")
        b0 = (hx - 105, YH - 105)
        c.arrow(b0, (hx, YH), 0, R, color=BLUE, lw=3.0, head=16)
        c.ax.plot([b0[0]], [b0[1]], "o", ms=9, color=BLUE)
        c.text(b0[0] - 6, b0[1] - 38, BL[j], fs=24, color=BLUE)
    c.text(XS[-1] + 120, YH, T("units"), fs=26, color=MUTED, ha="left")


def key(c, x, y):
    for k, (w, lab) in enumerate(((1.0, "strong +"), (0.25, "weak +"), (-0.6, "-"))):
        yy = y + k * 42
        edge(c, (x - R - 6, yy), (x + 150 + R + 10, yy), w)
        c.text(x + 175, yy, T(lab), fs=20, color=MUTED, ha="left")


# ---- fully connected ----
rng = np.random.default_rng(3)
k = 3
HX = [XS[1], XS[2], XS[3]]
Wfc = rng.uniform(0.1, 1.0, size=(n, k)) * rng.choice([-1, 1], size=(n, k), p=[0.4, 0.6])
c = Canvas(1960, 1050)
for i, x in enumerate(XS):
    for j, hx in enumerate(HX):
        edge(c, (x, YI), (hx, YH), Wfc[i, j])
inputs(c)
units(c, HX, [rf"$b_{j + 1}$" for j in range(k)])
key(c, 80, 900)
c.save("s4-units-fc-v4", OUT)

# ---- convolutional ----
kern = np.array([-1, 2, -1]) / 2
c = Canvas(1960, 1050)
m = n - 2
for j in range(m):
    hx = XS[j + 1]
    for d in range(3):
        edge(c, (XS[j + d], YI), (hx, YH), kern[d])
inputs(c)
units(c, [XS[j + 1] for j in range(m)], [r"$b$"] * m)
yb = YH - 205
x0, x1 = XS[1] - 70, XS[n - 2] + 110
c.ax.plot([x0, x0, x1, x1], [yb + 18, yb, yb, yb + 18], color=TEXT, lw=2.4, zorder=6)
c.ax.plot([(x0 + x1) / 2] * 2, [yb, yb - 18], color=TEXT, lw=2.4, zorder=6)
c.text((x0 + x1) / 2, yb - 55, T("one kernel at 3 positions = one feature map"), fs=27)
key(c, 80, 900)
c.save("s4-units-conv-v5", OUT)
