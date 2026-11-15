"""s4-dense-neuron-unit: the fully connected counterpart of s4-conv-neuron-unit. The same S2 neuron (weighted sum ->
bias -> squash), but the unit sees the WHOLE 7x7 image X through a whole 7x7 weight grid W: 49 inputs, 49 weights
of its own (one per pixel), every pixel wired to Sigma. Weights are arbitrary small integers (seeded) on the shared
diverging scale (red +, white 0, blue -); bias b = -1 blue, g = ReLU red. Same layout as the conv unit so the two
can be compared: only the size of the window and the weight grid change."""
from s4_web_common import *

ACT = "#b3302f"
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
rng = np.random.default_rng(3)
while True:
    W = rng.integers(-2, 3, size=(7, 7))
    s = int((X * W).sum())
    if 4 <= s <= 9:
        break
b = -1
z = s + b
h = max(z, 0)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731

c = Canvas(2300, 860)
PC = 62
PX, PY = 120, 150
fx, tx = grey_cells(X, 0, 1)
grid(c, PX, PY, X, PC, fcs=fx, tc=tx, fmt="{:d}", fs=22)
labels(c, PX + 3.5 * PC, PY, PY + 7 * PC, r"$\mathrm{the\ whole\ image}\ X$", None, r"$7 \times 7$")
R = 62
SX, SY = 1300, PY + 3.5 * PC
WC = 44
KX, KY = 720, SY - 3.5 * WC
cols = dcol(W, 2)
for i in range(7):
    for j in range(7):
        x0, y0 = PX + (j + 0.5) * PC, PY + (i + 0.5) * PC
        c.ax.plot([x0 + 0.3 * PC, SX - 78], [y0, SY + (i - 3) * 9], color=cols[i][j], lw=1.6, zorder=1, alpha=0.75)
grid(c, KX, KY, W, WC, fcs=cols, fmt=SG, fs=14, z=5)
labels(c, KX + 3.5 * WC, KY, KY + 7 * WC, "weights", r"$W$", r"$7 \times 7$", fs=26, gap=40)
c.node((SX, SY), 78, label=r"$\Sigma$", fs=44)
b0 = (SX, SY + 260)
c.arrow(b0, (SX, SY), 0, 78, color=BLUE, lw=3.6, head=26)
c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
c.text(SX, b0[1] + 55, rf"$b = {b}$", fs=30, color=BLUE)
G, Hn = (1700, SY), (2100, SY)
c.arrow((SX, SY), G, 78, R, lw=3.6, head=26)
c.text((SX + G[0]) / 2, SY - 48, rf"$z = {z}$", fs=32)
c.node(G, R, icon="relu", icon_color=ACT)
c.text(G[0], G[1] + 100, r"$g = \mathrm{ReLU}$", fs=28, color=ACT)
c.arrow(G, Hn, R, R, lw=3.6, head=26)
c.node(Hn, R, label=r"$h$", fs=40)
c.text(Hn[0], Hn[1] + 100, rf"$h = {h}$", fs=28)
c.save("s4-dense-neuron-unit", OUT)
print(W, s, z, h)
