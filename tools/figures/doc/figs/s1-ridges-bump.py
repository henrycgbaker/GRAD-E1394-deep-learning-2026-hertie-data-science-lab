"""s1-ridges-bump (house style; after Pascal Vincent's slides, companion notes week 2).
Four sigmoid units y_1..y_4 over the (x_1, x_2) plane, each a soft step (ridge) along one direction; the output unit
z_1 adds them and squashes the sum, which leaves a bump where all four are 'on'. Labels follow the doc text
(y_1..y_4 hidden, z_1 output). Ridges TEAL (layer 1 output), the bump PLUM (the idea)."""
import numpy as np
from s1_common import Canvas, OUT, LAYER, ACT, MUTED, TEAL, PLUM, tint

sig = lambda t: 1 / (1 + np.exp(-t))            # noqa: E731
g = np.linspace(-3, 3, 41)
X1, X2 = np.meshgrid(g, g)
k = 4.0
Y = [sig(k * (X1 + 1)), sig(-k * (X1 - 1)), sig(k * (X2 + 1)), sig(-k * (X2 - 1))]
Z = sig(6 * (sum(Y) - 3.5))

c = Canvas(2400, 1520)
# --- network in the middle (canvas units, y grows down)
R = 52
xin = [(1040, 1380), (1360, 1380)]
hid = [(800, 1040), (1066, 1040), (1333, 1040), (1600, 1040)]
out = (1200, 700)
for i, (hx, hy) in enumerate(hid):
    for (ix, iy) in xin:
        c.arrow((ix, iy), (hx, hy), R, R, color=LAYER[0], lw=2.6, head=18)
    c.arrow((hx, hy), out, R, R, color=LAYER[1], lw=2.6, head=18)
    p0 = (hx + 0.35 * R, hy + 2.0 * R)
    c.arrow(p0, (hx, hy), 0, R, color=LAYER[0], lw=2.4, head=16)
    c.ax.plot([p0[0]], [p0[1]], "o", ms=6, color=LAYER[0], zorder=2)
    c.node((hx, hy), R, icon="sigmoid", icon_color=ACT, lw=4)
    c.text(hx - 1.05 * R, hy - 1.05 * R, rf"$y_{i + 1}$", fs=24, ha="right")
p0 = (out[0] + 0.35 * R, out[1] + 2.0 * R)
c.arrow(p0, out, 0, R, color=LAYER[1], lw=2.4, head=16)
c.ax.plot([p0[0]], [p0[1]], "o", ms=6, color=LAYER[1], zorder=2)
c.node(out, R, icon="sigmoid", icon_color=ACT, lw=4)
c.text(out[0] - 1.1 * R, out[1] - 1.0 * R, r"$z_1$", fs=26, ha="right")
for k_, (ix, iy) in enumerate(xin):
    c.node((ix, iy), R, label=rf"$x_{k_ + 1}$", fs=26, lw=4)


# --- surfaces (3-D insets, figure-fraction positions)
def surf(rect, F, col, zlab):
    ax = c.fig.add_axes(rect, projection="3d")
    ax.patch.set_alpha(0)
    ax.plot_surface(X1, X2, F, color=tint(col, 0.45), edgecolor=tint(col, 0.9), linewidth=0.25,
                    rstride=2, cstride=2, shade=False, alpha=1.0)
    ax.view_init(elev=28, azim=-60)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_zlim(0, 1.05)
    ax.set_xlabel(r"$x_1$", fontsize=13, labelpad=-12)
    ax.set_ylabel(r"$x_2$", fontsize=13, labelpad=-12)
    ax.set_zlabel(zlab, fontsize=15, labelpad=-12)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("#bbbbbb")
        a.line.set_color("#777777")
    ax.grid(False)
    ax.set_box_aspect((1, 1, 0.55))


W_, H_ = 2400, 1520
fr = lambda x, y, w, h: [x / W_, 1 - (y + h) / H_, w / W_, h / H_]   # noqa: E731
surf(fr(20, 900, 560, 520), Y[0], TEAL, r"$y_1$")
surf(fr(90, 400, 560, 520), Y[1], TEAL, r"$y_2$")
surf(fr(1720, 400, 560, 520), Y[2], TEAL, r"$y_3$")
surf(fr(1790, 900, 560, 520), Y[3], TEAL, r"$y_4$")
surf(fr(890, 10, 620, 520), Z, PLUM, r"$z_1$")
c.save("s1-ridges-bump", OUT)
