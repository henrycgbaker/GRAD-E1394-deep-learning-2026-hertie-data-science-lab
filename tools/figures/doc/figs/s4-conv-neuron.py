"""s4-conv-neuron: the S2 neuron again, with a convolution as its weighted sum: weighted sum -> bias -> squash.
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

c = Canvas(2700, 1640)
# ---------------- top: one unit ------------------------------------------------------------------
TY = 150
PC = 82
PX, PY = 120, TY
P = X[0:3, 0:3]
fx, tx = grey_cells(P, 0, 1)
grid(c, PX, PY, P, PC, fcs=fx, tc=tx, fmt="{:d}", fs=26)
rect(c, PX, PY, 3 * PC, 3 * PC, fc="none", ec=OCHRE, lw=7, z=8)
labels(c, PX + 1.5 * PC, PY, PY + 3 * PC, r"$\mathrm{window\ of}\ X$", None, r"$3 \times 3$")
R = 62
SX, SY = 1000, PY + 1.5 * PC
# nine weighted lines, one per pixel, coloured by its weight
for i in range(3):
    for j in range(3):
        x0, y0 = PX + (j + 0.5) * PC, PY + (i + 0.5) * PC
        col = dcol(W, 2)[i][j]
        c.ax.plot([x0 + 0.3 * PC, SX - 78], [y0, SY + (i - 1) * 18], color=col, lw=3.0, zorder=1, alpha=0.9)
# the kernel, drawn over the lines, as "the weights"
KC = 60
KX, KY = 560, SY - 1.5 * KC
grid(c, KX, KY, W, KC, fcs=dcol(W, 2), fmt=SG, fs=19, z=5)
labels(c, KX + 1.5 * KC, KY, KY + 3 * KC, "kernel", r"$W$", None, fs=26, gap=40)
c.node((SX, SY), 78, label=r"$\Sigma$", fs=44)
# bias stub
b0 = (SX, SY + 260)
c.arrow(b0, (SX, SY), 0, 78, color=BLUE, lw=3.6, head=26)
c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
c.text(SX, b0[1] + 55, r"$b = -1$", fs=30, color=BLUE)
# z, g, h
G, Hn = (1450, SY), (1900, SY)
c.arrow((SX, SY), G, 78, R, lw=3.6, head=26)
c.text((SX + G[0]) / 2, SY - 48, r"$z = 5$", fs=32)
c.node(G, R, icon="relu", icon_color=ACT)
c.text(G[0], G[1] + 100, r"$g = \mathrm{ReLU}$", fs=28, color=ACT)
c.arrow(G, Hn, R, R, lw=3.6, head=26)
c.node(Hn, R, label=r"$h$", fs=40)
c.text(Hn[0], Hn[1] + 100, r"$h = 5$", fs=28)
# ---------------- bottom: every position, as maps -----------------------------------------------
BY = 820
MC = 66
gx = 120
fx, tx = grey_cells(X, 0, 1)
grid(c, gx, BY, X, MC, fcs=fx, tc=tx, fmt="{:d}", fs=22)
rect(c, gx, BY, 3 * MC, 3 * MC, fc="none", ec=OCHRE, lw=6, z=8)
labels(c, gx + 3.5 * MC, BY, BY + 7 * MC, "image", r"$X$", r"$7 \times 7$", fs=28)
maps = [(S, "weighted sums", r"$X \star W$"), (Z, r"$\mathrm{pre}$-$\mathrm{activation}$", r"$Z = X \star W + b$"),
        (H, "activation", r"$H = g(Z)$")]
mx = gx + 7 * MC + 190
my = BY + MC
ops = [r"$\star\ W$", r"$+\ b$", r"$g$"]
opc = [BLUE, BLUE, ACT]
prev_right = gx + 7 * MC
for k, (M, title, sym) in enumerate(maps):
    ax0 = prev_right + 40
    harrow(c, (ax0, my + 2.5 * MC), (mx - 40, my + 2.5 * MC), lw=3)
    c.text((ax0 + mx - 40) / 2, my + 2.5 * MC - 42, ops[k], fs=30, color=opc[k])
    grid(c, mx, my, M, MC, fcs=dcol(M, LIM), fmt=SG, fs=21)
    rect(c, mx, my, MC, MC, fc="none", ec=OCHRE, lw=6, z=9)
    labels(c, mx + 2.5 * MC, my, my + 5 * MC, title, sym, r"$5 \times 5$", fs=28)
    prev_right = mx + 5 * MC
    mx = prev_right + 210
pass  # dkey(c, prev_right - 2.5 * MC, my + 5 * MC + 175)
# the S2 formulas, same colours as the neuron figure
rend = c.fig.canvas.get_renderer()
inv = c.ax.transData.inverted()
pieces = [(r"$z\ =\ \sum_{p,q} X_{pq}\,$", TEXT), (r"$W_{pq}$", BLUE), (r"$\ +\ b$", BLUE),
          (r"$,\qquad\quad h\ =\ $", TEXT), (r"$g$", ACT), (r"$(z)$", TEXT)]
ts, x0, y = [], 0, 1545
for s_, col in pieces:
    t = c.ax.text(x0, y, s_, fontsize=34, color=col, ha="left", va="baseline", zorder=7)
    bb = t.get_window_extent(rend)
    x0 = inv.transform((bb.x1, 0))[0]
    ts.append(t)
for t in ts:
    px, py = t.get_position()
    t.set_position((px + 1350 - x0 / 2, py))
c.save("s4-conv-neuron", OUT)
print(S, Z, H, sep="\n")
