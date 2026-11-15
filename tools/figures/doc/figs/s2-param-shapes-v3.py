"""s2-param-shapes-v3: as v2, but closer to a screen ratio: the gradient vector is narrower, centred on the brace, with
"P = 235,146 numbers" over its top, and the optimiser box sits underneath it instead of to the right.
(house style): parameters and their gradients have the same shapes.
Left: the parameters of a 784 -> 256 -> 128 -> 10 MLP (W(l), b(l)), each block drawn to scale (width = units,
height = inputs). Middle: their gradients dL/dW(l), dL/db(l), identical shapes, TERRA. Right: together they form
the gradient vector, one number per parameter (P = 235,146), which the optimiser uses."""
from matplotlib.patches import Rectangle
import sys
from s1_common import Canvas, OUT as _OUT, box, arr, tint, TERRA, MUTED, INK, LAYER

OUT = sys.argv[1] if len(sys.argv) > 1 else _OUT
c = Canvas(2200, 1000)
shapes = [(784, 256), (256, 128), (128, 10)]
P = sum(a * b + b for a, b in shapes)
assert P == 235146
XP, XG = 560, 1040                               # left edges of the parameter and gradient columns
y = 150
rows = []
for l, (din, dout) in enumerate(shapes):
    w, h = max(12, dout / 256 * 150), max(14, din / 784 * 300)
    rows.append((y, w, h, rf"$\mathbf{{W}}^{{({l + 1})}}$", rf"${din} \times {dout}$", l))
    y += h + 30
    rows.append((y, max(8, dout / 256 * 150), 16, rf"$\mathbf{{b}}^{{({l + 1})}}$", rf"$1 \times {dout}$", l))
    y += 16 + 55
for (y0, w, h, name, shp, l) in rows:
    c.ax.add_patch(Rectangle((XP, y0), w, h, fc=tint(LAYER[l], 0.3), ec=LAYER[l], lw=2.6, zorder=2))
    c.ax.add_patch(Rectangle((XG, y0), w, h, fc=tint(TERRA, 0.18), ec=TERRA, lw=2.6, zorder=2))
    c.text(XP - 30, y0 + h / 2, name + r"$\!:\ $" + shp, fs=22, ha="right", color=INK)
    gname = name.replace("$", "")
    c.text(XG + 190, y0 + h / 2, rf"$\partial \mathcal{{L}} / \partial {gname}$", fs=22, ha="left", color=TERRA)
c.text(XP + 75, 70, r"$\mathrm{parameters}\ \theta$", fs=26, color=INK)
c.text(XG + 75, 70, r"$\mathrm{gradients}\ \partial \mathcal{L} / \partial \theta$", fs=26, color=TERRA)
# brace -> gradient vector -> optimiser
yb0, yb1 = rows[0][0], rows[-1][0] + rows[-1][2]
xb = 1450
c.ax.plot([xb, xb + 30, xb + 30, xb + 60, xb + 30, xb + 30, xb], [yb0, yb0, (yb0 + yb1) / 2 - 20, (yb0 + yb1) / 2,
          (yb0 + yb1) / 2 + 20, yb1, yb1], color=MUTED, lw=2.6, solid_joinstyle="round")
ym = (yb0 + yb1) / 2
# the gradient vector, written out: one entry per parameter, stacked, centred on the brace
entries = [r"$\partial \mathcal{L} / \partial W^{(1)}_{1,1}$", r"$\vdots$", r"$\partial \mathcal{L} / \partial W^{(1)}_{784,256}$",
           r"$\partial \mathcal{L} / \partial b^{(1)}_{1}$", r"$\vdots$", r"$\partial \mathcal{L} / \partial W^{(3)}_{128,10}$",
           r"$\partial \mathcal{L} / \partial b^{(3)}_{10}$"]
xv, step = 1935, 62
top = ym - (len(entries) - 1) * step / 2 - 35
for k, e in enumerate(entries):
    c.text(xv, top + 35 + k * step, e, fs=19, color=TERRA)
bot = top + 35 + (len(entries) - 1) * step + 35
for sgn, xx in ((-1, xv - 135), (1, xv + 135)):
    c.ax.plot([xx - sgn * 16, xx, xx, xx - sgn * 16], [top, top, bot, bot], color=TERRA, lw=2.6)
c.text(1540, ym, r"$\nabla_\theta \mathcal{L}\ =$", fs=32, ha="left", color=TERRA)
c.text(xv, top - 40, r"$P = 235{,}146\ \mathrm{numbers}$", fs=22, color=INK)
yo = bot + 190
arr(c, (xv, bot + 20), (xv, yo - 85), color=MUTED, lw=3.0)
box(c, xv, yo, 420, 150, ec=INK, lw=3.0, r=14)
c.text(xv, yo - 35, r"$\mathrm{Optimiser}\!:$", fs=24, color=MUTED)
c.text(xv, yo + 28, r"$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}$", fs=26)
c.save("s2-param-shapes-v3", OUT)
