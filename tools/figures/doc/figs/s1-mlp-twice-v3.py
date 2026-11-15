"""s1-mlp-twice-v3: one output unit, identity activation (was K = 4 softmax outputs).
from v2: a 4 -> 6 -> 5 -> 4 MLP as a network (top) and as matrices (bottom), plus each layer's
equation on one line under its label. v2: wider and more varied layers, K = 4 classes with softmax output
units (and softmax(.) after z^(3)), g(.) instead of g, the LaTeX equations moved into the figure.
Colours: W, b in the layer colour (1 BLUE, 2 TEAL, 3 PLUM); vectors grey/black; only the activation red."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_common import W, Canvas, LAYER, MUTED, INK, ACT, grid, tint

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
sizes = [4, 6, 5, 1]
S, YM = 30, 860
GREY = "#eeeeee"
GAP = 70                                         # room for an operator between two matrices

# ---- matrix row, laid out left to right; remember the x of x, h1, h2, y_hat
seq = []                                         # (kind, payload)
d0, d1, d2, K = sizes
P = [tint(L, 0.3) for L in LAYER]
seq += [("m", (1, d0, GREY, r"$\mathbf{x}$", r"$1 \times d$", "x")), ("o", r"$\times$"),
        ("m", (d0, d1, P[0], r"$\mathbf{W}^{(1)}$", r"$d \times d_1$", None)), ("o", r"$+$"),
        ("m", (1, d1, P[0], r"$\mathbf{b}^{(1)}$", r"$1 \times d_1$", None)), ("o", r"$=$"),
        ("m", (1, d1, GREY, r"$\mathbf{z}^{(1)}$", r"$1 \times d_1$", None)), ("g", r"$g(\cdot)$"),
        ("m", (1, d1, GREY, r"$\mathbf{h}^{(1)}$", r"$1 \times d_1$", "h1")), ("o", r"$\times$"),
        ("m", (d1, d2, P[1], r"$\mathbf{W}^{(2)}$", r"$d_1 \times d_2$", None)), ("o", r"$+$"),
        ("m", (1, d2, P[1], r"$\mathbf{b}^{(2)}$", r"$1 \times d_2$", None)), ("o", r"$=$"),
        ("m", (1, d2, GREY, r"$\mathbf{z}^{(2)}$", r"$1 \times d_2$", None)), ("g", r"$g(\cdot)$"),
        ("m", (1, d2, GREY, r"$\mathbf{h}^{(2)}$", r"$1 \times d_2$", "h2")), ("o", r"$\times$"),
        ("m", (d2, K, P[2], r"$\mathbf{w}^{(3)}$", r"$d_2 \times 1$", None)), ("o", r"$+$"),
        ("m", (1, K, P[2], r"$b^{(3)}$", r"$1 \times 1$", None)), ("o", r"$=$"),
        ("m", (1, K, GREY, r"$z^{(3)}$", r"$1 \times 1$", None)), ("g", r"$\mathrm{id}(\cdot)$"),
        ("m", (1, K, GREY, r"$\hat{y}$", r"$1 \times 1$", "y"))]
x = 90
place, anchors = [], {}
for kind, p in seq:
    if kind == "m":
        w = max(p[1] * S, 110)
        place.append(("m", x + w / 2, p))
        if p[5]:
            anchors[p[5]] = x + w / 2
        x += w
    else:
        gw = {"o": GAP, "g": 150 if "softmax" not in p else 250}[kind]
        place.append((kind, x + gw / 2, p))
        x += gw
WIDTH = x + 230
c = Canvas(WIDTH, 1220)
for kind, xc, p in place:
    if kind == "m":
        r, k, fill, name, shape, _ = p
        grid(c, xc - k * S / 2, YM - r * S / 2, r, k, S, fill)
        c.text(xc, 690, name, fs=26)
        c.text(xc, 990, shape, fs=20, color=MUTED)
    elif kind == "o":
        c.text(xc, YM, p, fs=28, color="#555555")
    else:
        c.text(xc, YM, r"$\longrightarrow$", fs=30, color="#555555")
        c.text(xc, YM - 38, p, fs=24, color=ACT)

# ---- network on top, its columns over x, h1, h2, y_hat
NX = [anchors[k] for k in ("x", "h1", "h2", "y")]
R, SP, YC = 32, 84, 330
ys = [[YC + (k - (m - 1) / 2) * SP for k in range(m)] for m in sizes]
for l in range(3):
    for ya in ys[l]:
        for yb in ys[l + 1]:
            c.arrow((NX[l], ya), (NX[l + 1], yb), R, R, color=LAYER[l], lw=1.8, head=12)
    for yb in ys[l + 1]:
        p0 = (NX[l + 1] + 0.35 * R, yb - 1.55 * R)
        c.arrow(p0, (NX[l + 1], yb), 0, R, color=LAYER[l], lw=2.0, head=12)
        c.ax.plot([p0[0]], [p0[1]], "o", ms=5, color=LAYER[l], zorder=2)
    c.text((NX[l] + NX[l + 1]) / 2, 40, rf"$\mathbf{{W}}^{{({l + 1})}}$" if l < 2 else r"$\mathbf{w}^{(3)}$", fs=24, color=LAYER[l])
for k, y in enumerate(ys[0]):
    c.node((NX[0], y), R, label=rf"$x_{k + 1}$", fs=17, lw=3.2)
for l in (1, 2):
    for y in ys[l]:
        c.node((NX[l], y), R, icon="sigmoid", icon_color=ACT, lw=3.2)
for y in ys[3]:
    c.node((NX[3], y), R, icon="identity", icon_color=ACT, lw=3.2)
for xx in NX:
    c.ax.plot([xx, xx], [600, 655], color="#bbbbbb", lw=1.8, ls=(0, (4, 4)), zorder=0)

# ---- row labels and one-line equations
rend = c.fig.canvas.get_renderer()
inv = c.ax.transData.inverted()


def line(xc, y, pieces, fs=19):
    ts = [c.ax.text(0, y, s_, fontsize=fs, color=col, ha="left", va="baseline") for s_, col in pieces]
    ws = [inv.transform((t.get_window_extent(rend).x1, 0))[0] - inv.transform((t.get_window_extent(rend).x0, 0))[0]
          for t in ts]
    x0 = xc - sum(ws) / 2
    for t, w in zip(ts, ws):
        t.set_x(x0)
        x0 += w


for xc, s in zip(NX, ("input", "hidden 1", "hidden 2", "output")):
    c.text(xc, 1060, W(s, bf=True), fs=23, color=INK)
line(NX[1], 1140, [(r"$\mathbf{h}^{(1)} = $", INK), (r"$g($", ACT), (r"$\mathbf{x}\,$", INK),
                   (r"$\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$", LAYER[0]), (r"$)$", ACT)])
line(NX[2], 1140, [(r"$\mathbf{h}^{(2)} = $", INK), (r"$g($", ACT), (r"$\mathbf{h}^{(1)}\,$", INK),
                   (r"$\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$", LAYER[1]), (r"$)$", ACT)])
line(NX[3] - 40, 1140, [(r"$\hat{y} = $", INK), (r"$\mathrm{id}($", ACT), (r"$\mathbf{h}^{(2)}\,$", INK),
                         (r"$\mathbf{w}^{(3)} + b^{(3)}$", LAYER[2]), (r"$)$", ACT)])
c.save("s1-mlp-twice-v3", OUT)
print("wrote", OUT)
