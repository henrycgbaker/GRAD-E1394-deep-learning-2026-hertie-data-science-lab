"""s4-conv-neuron-unit-v2: s4-conv-neuron-unit with the whole image X drawn, greyed out, and only the 3x3 window the kernel is on at full contrast (outlined gold); the nine lines run from that window through the kernel to Sigma.
From s4-conv-neuron-split: s4-conv-neuron as two separate figures (no formula; the formula is a LaTeX block in the doc):
s4-conv-neuron-unit (top: one position) and s4-conv-neuron-maps (bottom: every position).
Original note: s4-conv-neuron: the S2 neuron again, with a convolution as its weighted sum: weighted sum -> bias -> squash.
Top: one position. The 3x3 patch of X under the window (the vertical line) feeds a Sigma node through the kernel W
(the weighted sum, X_pq W_pq summed = 6); the bias b = -1 comes in from below (z = 5); the squash g = ReLU gives
h = 5. Same layout, node style and colours as s1-neuron-simple (weights and bias blue, g red).
Bottom: every position at once, as maps: X star W (the weighted sums) -> + b -> Z (pre-activation) -> ReLU ->
H (activation map). The bias pushes the weak +1 responses (the end of the horizontal line) to 0, and the ReLU
removes all the negatives, so only the vertical line survives. Maps on the shared diverging scale (red +, white 0,
blue -), image grey, the followed window and its cell gold."""
from s4_web_common import *

ACT = "#b3302f"
W = np.array([[-1, 2, -1]] * 3)
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
b = -1
S = corr(X, W)
Z = S + b
H = np.maximum(Z, 0)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
LIM = float(np.abs(Z).max())

c = Canvas(2250, 760)
PC = 60
PX, PY = 100, 160
fx, tx = grey_cells(X, 0, 1)
fade = [[fx[i][j] if (i < 3 and j < 3) else tint(fx[i][j], 0.16) for j in range(7)] for i in range(7)]
tfade = [[tx[i][j] if (i < 3 and j < 3) else "#c9c9c9" for j in range(7)] for i in range(7)]
grid(c, PX, PY, X, PC, fcs=fade, tc=tfade, fmt="{:d}", fs=22, outline="#bbbbbb")
rect(c, PX, PY, 3 * PC, 3 * PC, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, PX + 3.5 * PC, PY, PY + 7 * PC, "image", r"$X$", r"$7 \times 7$")
R = 62
SX, SY = 1180, PY + 3.5 * PC
KC = 60
KX, KY = 720, SY - 1.5 * KC
cols = dcol(W, 2)
for i in range(3):
    for j in range(3):
        x0, y0 = PX + (j + 0.5) * PC, PY + (i + 0.5) * PC
        c.ax.plot([x0 + 0.3 * PC, KX + (j + 0.5) * KC], [y0, KY + (i + 0.5) * KC], color=cols[i][j], lw=2.6,
                  zorder=1, alpha=0.9)
        c.ax.plot([KX + (j + 0.5) * KC, SX - 78], [KY + (i + 0.5) * KC, SY + (i - 1) * 18], color=cols[i][j],
                  lw=2.6, zorder=1, alpha=0.9)
grid(c, KX, KY, W, KC, fcs=cols, fmt=SG, fs=19, z=7)
labels(c, KX + 1.5 * KC, KY, KY + 3 * KC, "kernel", r"$W$", r"$3 \times 3$", fs=26, gap=40)
c.node((SX, SY), 78, label=r"$\Sigma$", fs=44)
b0 = (SX, SY + 240)
c.arrow(b0, (SX, SY), 0, 78, color=BLUE, lw=3.6, head=26)
c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
c.text(SX, b0[1] + 55, r"$b = -1$", fs=30, color=BLUE)
G, Hn = (1620, SY), (2060, SY)
c.arrow((SX, SY), G, 78, R, lw=3.6, head=26)
c.text((SX + G[0]) / 2, SY - 48, r"$z = 5$", fs=32)
c.node(G, R, icon="relu", icon_color=ACT)
c.text(G[0], G[1] + 100, r"$g = \mathrm{ReLU}$", fs=28, color=ACT)
c.arrow(G, Hn, R, R, lw=3.6, head=26)
c.node(Hn, R, label=r"$h$", fs=40)
c.text(Hn[0], Hn[1] + 100, r"$h = 5$", fs=28)
c.save("s4-conv-neuron-unit-v2", OUT)
