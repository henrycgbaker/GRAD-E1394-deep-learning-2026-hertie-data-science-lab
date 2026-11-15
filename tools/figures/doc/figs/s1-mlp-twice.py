"""s1-mlp-twice (house style): a 3 -> 4 -> 4 -> 2 MLP as a network (top) and as matrices (bottom).
Each layer's weights and bias carry its colour (layer 1 BLUE, 2 TEAL, 3 PLUM) in both views; activations are
grey row vectors; the output layer has no activation (logits)."""
from s1_common import W, Canvas, OUT, LAYER, MUTED, INK, ACT, grid, op, tint

c = Canvas(3000, 1080)
R = 34
NX = [150, 1150, 2150, 2850]                       # x of the input, h(1), h(2), output columns
sizes = [3, 4, 4, 2]
ys = [[260 + (k - (m - 1) / 2) * 105 for k in range(m)] for m in sizes]
for l in range(3):
    for ya in ys[l]:
        for yb in ys[l + 1]:
            c.arrow((NX[l], ya), (NX[l + 1], yb), R, R, color=LAYER[l], lw=2.0, head=13)
    for yb in ys[l + 1]:                            # bias stubs in the layer colour
        p0 = (NX[l + 1] + 0.35 * R, yb - 1.6 * R)
        c.arrow(p0, (NX[l + 1], yb), 0, R, color=LAYER[l], lw=2.2, head=13)
        c.ax.plot([p0[0]], [p0[1]], "o", ms=5, color=LAYER[l], zorder=2)
    c.text((NX[l] + NX[l + 1]) / 2, 40, rf"$\mathbf{{W}}^{{({l + 1})}}$", fs=24, color=LAYER[l])
for k, y in enumerate(ys[0]):
    c.node((NX[0], y), R, label=rf"$x_{k + 1}$", fs=18, lw=3.4)
for l in (1, 2):
    for y in ys[l]:
        c.node((NX[l], y), R, icon="sigmoid", icon_color=ACT, lw=3.4)
for y in ys[3]:
    c.node((NX[3], y), R, lw=3.4)
for x in NX:                                        # dashed guides from each column to its vector below
    c.ax.plot([x, x], [480, 590], color="#bbbbbb", lw=1.8, ls=(0, (4, 4)), zorder=0)

# matrix row
S, YM = 34, 790
GREY = "#eeeeee"


def mat(xc, r, k, fill, name, shape):
    x0 = xc - k * S / 2
    grid(c, x0, YM - r * S / 2, r, k, S, fill)
    c.text(xc, 640, name, fs=27)
    c.text(xc, 925, shape, fs=21, color=MUTED)


items = [  # (centre x, rows, cols, fill, name, shape)
    (150, 1, 3, GREY, r"$\mathbf{x}$", r"$1 \times d$"),
    (390, 3, 4, tint(LAYER[0], 0.3), r"$\mathbf{W}^{(1)}$", r"$d \times d_1$"),
    (620, 1, 4, tint(LAYER[0], 0.3), r"$\mathbf{b}^{(1)}$", r"$1 \times d_1$"),
    (880, 1, 4, GREY, r"$\mathbf{z}^{(1)}$", r"$1 \times d_1$"),
    (1150, 1, 4, GREY, r"$\mathbf{h}^{(1)}$", r"$1 \times d_1$"),
    (1400, 4, 4, tint(LAYER[1], 0.3), r"$\mathbf{W}^{(2)}$", r"$d_1 \times d_2$"),
    (1640, 1, 4, tint(LAYER[1], 0.3), r"$\mathbf{b}^{(2)}$", r"$1 \times d_2$"),
    (1890, 1, 4, GREY, r"$\mathbf{z}^{(2)}$", r"$1 \times d_2$"),
    (2150, 1, 4, GREY, r"$\mathbf{h}^{(2)}$", r"$1 \times d_2$"),
    (2380, 4, 2, tint(LAYER[2], 0.3), r"$\mathbf{W}^{(3)}$", r"$d_2 \times K$"),
    (2580, 1, 2, tint(LAYER[2], 0.3), r"$\mathbf{b}^{(3)}$", r"$1 \times K$"),
    (2850, 1, 2, GREY, r"$\hat{\mathbf{y}}$", r"$1 \times K$"),
]
for it in items:
    mat(*it)
ops = [(270, r"$\times$"), (505, r"$+$"), (750, r"$=$"), (1015, "g"), (1280, r"$\times$"), (1520, r"$+$"),
       (1765, r"$=$"), (2020, "g"), (2275, r"$\times$"), (2480, r"$+$"), (2715, r"$=$")]
for x, s in ops:
    op(c, x, YM, s, fs=30)
for x, s in ((150, "input"), (1150, "hidden 1"), (2150, "hidden 2"), (2850, "logits")):
    c.text(x, 1010, W(s, bf=True), fs=23, color=INK)
c.save("s1-mlp-twice", OUT)
