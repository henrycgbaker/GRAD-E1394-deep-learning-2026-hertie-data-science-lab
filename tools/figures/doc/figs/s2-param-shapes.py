"""s2-param-shapes (house style): parameters and their gradients have the same shapes.
Left: the parameters of a 784 -> 256 -> 128 -> 10 MLP (W(l), b(l)), each block drawn to scale (width = units,
height = inputs). Middle: their gradients dL/dW(l), dL/db(l), identical shapes, TERRA. Right: together they form
the gradient vector, one number per parameter (P = 235,146), which the optimiser uses."""
from matplotlib.patches import Rectangle
from s1_common import Canvas, OUT, box, arr, tint, TERRA, MUTED, INK, LAYER

c = Canvas(2060, 900)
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
c.text(1540, ym - 60, r"$\nabla_\theta \mathcal{L}$", fs=34, ha="left", color=TERRA)
c.text(1540, ym + 10, r"$P = 235{,}146\ \mathrm{numbers}$", fs=22, ha="left", color=INK)
arr(c, (1780, ym + 50), (1780, ym + 170), color=MUTED, lw=3.0)
box(c, 1790, ym + 235, 440, 100, ec=INK, lw=3.0, r=14)
c.text(1790, ym + 235, r"$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}$", fs=28)
c.save("s2-param-shapes", OUT)
