"""s4-units-v4: writes s4-units-fc-v3 and s4-units-conv-v4: as before, but every weight edge is the same blue and the
weight's STRENGTH is shown by line thickness (thin = weak, thick = strong). FC: 28 different strengths; conv: the same
three strengths (1, 2, 1) repeated at every position.
v3 note: s4-units-conv-v3: s4-units-conv-v2 with a bracket over h_1..h_5: one kernel at 5 positions = one feature map.
From s4-units-fc-v2 / s4-units-conv-v2: as v1 plus a blue bias stub into every unit (FC: b_1..b_k, one per unit; conv: the same b, shared).
v1 note: s4-units-fc / s4-units-conv: the same layer drawn as units, in the S2 network style (inputs bottom, units top).
s4-units-fc: d = 7 inputs x_1..x_7 fully connected to 4 units: every input to every unit, each line its own weight
  (arbitrary values, seeded) -> a jumble of colours; 7 x 4 = 28 weights.
s4-units-conv: the same 7 inputs, locally connected: unit h_j sees only x_j, x_{j+1}, x_{j+2} (a window of 3), and
  every unit uses the SAME three weights, the kernel row (-1, +2, -1) -> the colour pattern blue-red-blue repeats;
  5 units, 3 weights. (The 1-D picture of a convolution; in 2-D the window is 3 x 3.)
Edges on the shared diverging scale (red +, white 0, blue -), units with a ReLU icon (red), as the S2 diagrams."""
from s4_web_common import *

ACT = "#b3302f"
n = 7
R = 50
XS = [180 + i * 230 for i in range(n)]
YI, YH = 800, 360


def inputs(c):
    for i, x in enumerate(XS):
        c.node((x, YI), r=R, label=rf"$x_{i + 1}$", fs=30)
    c.text(XS[-1] + 150, YI, T("inputs"), fs=26, color=MUTED, ha="left")


# ---- fully connected ----
rng = np.random.default_rng(7)
k = 4
HX = [XS[1] + j * (XS[5] - XS[1]) / (k - 1) for j in range(k)]
Wfc = rng.uniform(0.05, 1.0, size=(n, k))
LW = lambda a: 0.8 + 9.0 * a   # noqa: E731  strength -> line width
BL = [rf"$b_{j + 1}$" for j in range(k)]
c = Canvas(1960, 980)
for i, x in enumerate(XS):
    for j, hx in enumerate(HX):
        c.arrow((x, YI), (hx, YH), rp=R, rq=R, color=BLUE, lw=LW(Wfc[i, j]), head=10 + 10 * Wfc[i, j])
inputs(c)
for j, hx in enumerate(HX):
    c.node((hx, YH), r=R, icon="relu", icon_color=ACT)
    c.text(hx + 62, YH - 62, rf"$h_{j + 1}$", fs=28, ha="left")
    b0 = (hx - 105, YH - 105)
    c.arrow(b0, (hx, YH), 0, R, color=BLUE, lw=3.0, head=16)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=9, color=BLUE)
    c.text(b0[0] - 6, b0[1] - 38, BL[j], fs=24, color=BLUE)
c.text(XS[-1] + 150, YH, T("units"), fs=26, color=MUTED, ha="left")
c.save("s4-units-fc-v3", OUT)

# ---- convolutional (locally connected, shared weights) ----
kern = np.array([-1, 2, -1])
ka = np.abs(kern) / np.abs(kern).max()
c = Canvas(1960, 980)
m = n - 2
BL = [r"$b$"] * m
for j in range(m):
    hx = XS[j + 1]
    for d in range(3):
        c.arrow((XS[j + d], YI), (hx, YH), rp=R, rq=R, color=BLUE, lw=LW(ka[d]), head=10 + 10 * ka[d])
inputs(c)
for j in range(m):
    hx = XS[j + 1]
    c.node((hx, YH), r=R, icon="relu", icon_color=ACT)
    c.text(hx + 62, YH - 62, rf"$h_{j + 1}$", fs=28, ha="left")
    b0 = (hx - 105, YH - 105)
    c.arrow(b0, (hx, YH), 0, R, color=BLUE, lw=3.0, head=16)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=9, color=BLUE)
    c.text(b0[0] - 6, b0[1] - 38, BL[j], fs=24, color=BLUE)
c.text(XS[-1] + 150, YH, T("units"), fs=26, color=MUTED, ha="left")
yb = YH - 205
x0, x1 = XS[1] - 70, XS[n - 2] + 110
c.ax.plot([x0, x0, x1, x1], [yb + 18, yb, yb, yb + 18], color=TEXT, lw=2.4, zorder=6)
c.ax.plot([(x0 + x1) / 2] * 2, [yb, yb - 18], color=TEXT, lw=2.4, zorder=6)
c.text((x0 + x1) / 2, yb - 55, T("one kernel at 5 positions = one feature map"), fs=27)
c.save("s4-units-conv-v4", OUT)
