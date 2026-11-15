"""s1-net-8-3-5-v2 (house style, vertical): the 8 -> 3 -> 5 network read bottom to top, like the other network
diagrams; a greyed next layer above h(2) hints that the network carries on."""
from s1_common import Canvas, OUT, LAYER, MUTED, INK, ACT

GHOST = "#cfcfcf"
c = Canvas(1900, 1560)
R = 40
CX = 900
ROWS = [1380, 1000, 640, 300]                       # x, h1, h2, next (ghost)
sizes = [8, 3, 5, 3]
SP = [130, 300, 210, 300]
xs = [[CX + (k - (m - 1) / 2) * s for k in range(m)] for m, s in zip(sizes, SP)]

# ghost layer: arrows and units in pale grey
for xa in xs[2]:
    for xb in xs[3]:
        c.arrow((xa, ROWS[2]), (xb, ROWS[3]), R, R, color=GHOST, lw=2.0, head=12, ls=(0, (5, 4)))
for xb in xs[3]:
    c.node((xb, ROWS[3]), R, lw=3.0, ec=GHOST, icon="sigmoid", icon_color=GHOST)
c.text(CX, ROWS[3] - 105, r"$\mathrm{next\ layer}\ \cdots$", fs=24, color="#aaaaaa")

for l in range(2):
    for xa in xs[l]:
        for xb in xs[l + 1]:
            c.arrow((xa, ROWS[l]), (xb, ROWS[l + 1]), R, R, color=LAYER[l], lw=2.2, head=13)
    for xb in xs[l + 1]:                                # bias stubs, house style: from below-right, dot at the tail
        p0 = (xb + 2.1 * R, ROWS[l + 1] + 1.7 * R)
        c.arrow(p0, (xb, ROWS[l + 1]), 0, R, color=LAYER[l], lw=2.8, head=18)
        c.ax.plot([p0[0]], [p0[1]], "o", ms=9, color=LAYER[l], zorder=2)
    xr = xs[l + 1][-1]                                  # labels as in the other network figures
    c.text(xr + 2.1 * R + 18, ROWS[l + 1] + 1.7 * R + 14, rf"$\mathbf{{b}}^{{({l + 1})}}$", fs=30,
           color=LAYER[l], ha="left")
    c.text(xs[l + 1][0] - 1.4 * R - (60 if l == 0 else 40), (ROWS[l] + ROWS[l + 1]) / 2 + 10,
           rf"$\mathbf{{W}}^{{({l + 1})}}$", fs=34, color=LAYER[l], ha="right")
for k, x in enumerate(xs[0]):
    c.node((x, ROWS[0]), R, label=rf"$x_{k + 1}$", fs=22, lw=3.6)
for l in (1, 2):
    for x in xs[l]:
        c.node((x, ROWS[l]), R, icon="sigmoid", icon_color=ACT, lw=3.6)

# left: row names; right: shapes (as in the other network figures)
for y, s in zip(ROWS[:3], [r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{h}^{(2)}$"]):
    c.text(70, y, s, fs=32, ha="left", color=INK)
for y, s in zip(ROWS[:3], [r"$1 \times 8$", r"$1 \times 3$", r"$1 \times 5$"]):
    c.text(1830, y, s, fs=26, ha="right", color=INK)
for l, s in enumerate([r"$\mathbf{W}^{(1)}\!:\ 8 \times 3,\ \ \mathbf{b}^{(1)}\!:\ 1 \times 3$",
                       r"$\mathbf{W}^{(2)}\!:\ 3 \times 5,\ \ \mathbf{b}^{(2)}\!:\ 1 \times 5$"]):
    ym = (ROWS[l] + ROWS[l + 1]) / 2
    c.text(1830, ym - 18, s, fs=24, ha="right", color=LAYER[l])
    c.text(1830, ym + 26, [r"$24\ \mathrm{weights},\ 3\ \mathrm{biases}$", r"$15\ \mathrm{weights},\ 5\ \mathrm{biases}$"][l], fs=19, ha="right", color=MUTED)
c.save("s1-net-8-3-5-v2", OUT)
