"""s4-conv-neuron-maps-v4: v3 on the single-line input of the 3-channel e2e figure, as one 2D B&W channel:
5 x 5 image, one vertical line in the middle column, same kernel (-1 +2 -1 per row), b = -1 -> 3 x 3 maps.
v3 note: s4-conv-neuron-maps-v3: v2 plus an overbrace "feature map" over the pre-activation and activation maps.
v2 note: s4-conv-neuron-maps-v2: the maps figure of s4-conv-neuron-split with the 3x3 kernel W drawn on the first step (image star kernel -> weighted sums).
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
X = np.zeros((5, 5), int)
X[:, 2] = 1
b = -1
S = corr(X, W)
Z = S + b
H = np.maximum(Z, 0)
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
LIM = float(np.abs(Z).max())

# ---------------- bottom: every position, as maps -----------------------------------------------
c = Canvas(2450, 760)
BY = 210
MC = 66
gx = 120
fx, tx = grey_cells(X, 0, 1)
grid(c, gx, BY, X, MC, fcs=fx, tc=tx, fmt="{:d}", fs=22)
rect(c, gx, BY, 3 * MC, 3 * MC, fc="none", ec=OCHRE, lw=6, z=8)
labels(c, gx + 2.5 * MC, BY, BY + 5 * MC, "image", r"$X$", r"$5 \times 5$", fs=28)
maps = [(S, "weighted sums", r"$X \star W$"), (Z, r"$\mathrm{pre}$-$\mathrm{activation}$", r"$Z = X \star W + b$"),
        (H, "activation", r"$H = g(Z)$")]
my = BY + MC
KC2 = 56
kx = gx + 5 * MC + 150
c.text(gx + 5 * MC + 75, my + 1.5 * MC, r"$\star$", fs=44)
grid(c, kx, my + 1.5 * MC - 1.5 * KC2, W, KC2, fcs=dcol(W, 2), fmt=SG, fs=18)
labels(c, kx + 1.5 * KC2, my + 1.5 * MC - 1.5 * KC2, my + 1.5 * MC + 1.5 * KC2, "kernel", r"$W$", r"$3 \times 3$", fs=26, gap=40)
mx = kx + 3 * KC2 + 190
ops = [None, r"$+\ b$", r"$g$"]
opc = [BLUE, BLUE, ACT]
prev_right = kx + 3 * KC2
XL = []
for k, (M, title, sym) in enumerate(maps):
    ax0 = prev_right + 40
    harrow(c, (ax0, my + 1.5 * MC), (mx - 40, my + 1.5 * MC), lw=3)
    if ops[k]:
        c.text((ax0 + mx - 40) / 2, my + 1.5 * MC - 42, ops[k], fs=30, color=opc[k])
    XL.append((mx, mx + 3 * MC))
    grid(c, mx, my, M, MC, fcs=dcol(M, LIM), fmt=SG, fs=21)
    rect(c, mx, my, MC, MC, fc="none", ec=OCHRE, lw=6, z=9)
    labels(c, mx + 1.5 * MC, my, my + 3 * MC, title, sym, r"$3 \times 3$", fs=28)
    prev_right = mx + 3 * MC
    mx = prev_right + 290
# dkey(c, prev_right - 1.5 * MC, BY + 5 * MC + 120)


def brace(c, x0, x1, y, h=34, lw=2.6, col=TEXT):
    """curly overbrace from x0 to x1, tips at y (pointing down), cusp up at y - h"""
    t = np.linspace(0, 1, 200)
    half = (x1 - x0) / 2
    q = h / 2
    def seg(a, b, ya, yb):   # one smooth S from (a, ya) to (b, yb)
        s_ = 0.5 - 0.5 * np.cos(np.pi * t)
        return a + (b - a) * t, ya + (yb - ya) * s_
    r = min(40, half / 2)
    xs, ys = [], []
    for a, b, ya, yb in ((x0, x0 + r, y, y - q), (x0 + r, x0 + half - r, y - q, y - q),
                         (x0 + half - r, x0 + half, y - q, y - h), (x0 + half, x0 + half + r, y - h, y - q),
                         (x0 + half + r, x1 - r, y - q, y - q), (x1 - r, x1, y - q, y)):
        X_, Y_ = seg(a, b, ya, yb)
        xs += list(X_); ys += list(Y_)
    c.ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round", zorder=6)


yb = my - 95
brace(c, XL[1][0], XL[2][1], yb)
c.text((XL[1][0] + XL[2][1]) / 2, yb - 70, T("feature map"), fs=32)
c.save("s4-conv-neuron-maps-v4", OUT)
