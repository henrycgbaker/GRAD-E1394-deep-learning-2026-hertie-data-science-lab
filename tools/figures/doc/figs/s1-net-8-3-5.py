"""s1-net-8-3-5 (house style): the 8 -> 3 -> 5 network as a diagram, read left to right.
One arrow per weight: W(1) (8 x 3) = 24 arrows in BLUE, W(2) (3 x 5) = 15 arrows in TEAL; biases are stubs in the
layer colour; units carry the red activation icon."""
import numpy as np
from s1_common import Canvas, OUT, LAYER, MUTED, INK, ACT

c = Canvas(1700, 1240)
R = 40
X = [200, 820, 1440]
sizes = [8, 3, 5]
gap = 118
GAPS = [118, 230, 170]
ys = [[620 + (k - (m - 1) / 2) * g for k in range(m)] for m, g in zip(sizes, GAPS)]

for l in range(2):
    for ya in ys[l]:
        for yb in ys[l + 1]:
            c.arrow((X[l], ya), (X[l + 1], yb), R, R, color=LAYER[l], lw=2.2, head=13)
    for yb in ys[l + 1]:                                   # bias stubs, from above-left
        p0 = (X[l + 1] + 0.35 * R, yb - 2.0 * R)
        c.arrow(p0, (X[l + 1], yb), 0, R, color=LAYER[l], lw=2.4, head=16)
        c.ax.plot([p0[0]], [p0[1]], "o", ms=6, color=LAYER[l], zorder=2)
for k, y in enumerate(ys[0]):
    c.node((X[0], y), R, label=rf"$x_{k + 1}$", fs=22, lw=3.6)
for l in (1, 2):
    for y in ys[l]:
        c.node((X[l], y), R, icon="sigmoid", icon_color=ACT, lw=3.6)

top = ys[0][0] - 110
for x, s in zip(X, [r"$\mathbf{x}\!:\ 1 \times 8$", r"$\mathbf{h}^{(1)}\!:\ 1 \times 3$", r"$\mathbf{h}^{(2)}\!:\ 1 \times 5$"]):
    c.text(x, top, s, fs=24, color=INK)
bot = ys[0][-1] + 120
for l, s in enumerate([r"$\mathbf{W}^{(1)}\!:\ 8 \times 3$", r"$\mathbf{W}^{(2)}\!:\ 3 \times 5$"]):
    c.text((X[l] + X[l + 1]) / 2, bot, s, fs=24, color=LAYER[l])
    c.text((X[l] + X[l + 1]) / 2, bot + 50, [r"$24\ \mathrm{weights}$", r"$15\ \mathrm{weights}$"][l], fs=19, color=MUTED)
c.save("s1-net-8-3-5", OUT)
