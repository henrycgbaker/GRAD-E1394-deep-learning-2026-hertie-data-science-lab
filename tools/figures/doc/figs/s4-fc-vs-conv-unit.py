"""s4-fc-vs-conv-unit(-braces): s4-dense-neuron-unit (top) and s4-conv-neuron-unit-v2 (bottom) combined into one
figure with aligned columns, so the two units can be compared step for step. Top: the fully connected unit, the whole
7x7 image through its own 7x7 weights. Bottom: the convolutional unit, the whole image greyed out, only the 3x3 window
under the kernel at full contrast (gold). Both: Sigma, + b (blue), z, g = ReLU (red), h.
The -braces copy adds two underbraces below: the weighted sum + bias = the linear transformation, giving z (the
pre-activation); g = the non-linear activation, giving h (the activation)."""
import sys
from s4_web_common import *
from matplotlib.patches import FancyBboxPatch  # noqa: F401

ACT = "#b3302f"
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
Wk = np.array([[-1, 2, -1]] * 3)
rng = np.random.default_rng(3)
while True:
    Wd = rng.integers(-2, 3, size=(7, 7))
    if 4 <= int((X * Wd).sum()) <= 9:
        break
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
PX, PC = 150, 56
KX = 760
SX, G, Hn = 1300, 1720, 2120
R = 62


def tail(c, SY, z):
    c.node((SX, SY), 78, label=r"$\Sigma$", fs=44)
    b0 = (SX, SY + 200)
    c.arrow(b0, (SX, SY), 0, 78, color=BLUE, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
    c.text(SX + 30, b0[1] + 5, r"$b = -1$", fs=28, color=BLUE, ha="left")
    c.arrow((SX, SY), (G, SY), 78, R, lw=3.6, head=26)
    c.text((SX + G) / 2, SY - 48, rf"$z = {z}$", fs=32)
    c.node((G, SY), R, icon="relu", icon_color=ACT)
    c.text(G, SY + 100, r"$g = \mathrm{ReLU}$", fs=28, color=ACT)
    c.arrow((G, SY), (Hn, SY), R, R, lw=3.6, head=26)
    c.node((Hn, SY), R, label=r"$h$", fs=40)
    c.text(Hn, SY + 100, rf"$h = {max(z, 0)}$", fs=28)


def row(c, PY, conv):
    SY = PY + 3.5 * PC
    fx, tx = grey_cells(X, 0, 1)
    if conv:
        fade = [[fx[i][j] if (i < 3 and j < 3) else tint(fx[i][j], 0.16) for j in range(7)] for i in range(7)]
        tf = [[tx[i][j] if (i < 3 and j < 3) else "#c9c9c9" for j in range(7)] for i in range(7)]
        grid(c, PX, PY, X, PC, fcs=fade, tc=tf, fmt="{:d}", fs=20, outline="#bbbbbb")
        rect(c, PX, PY, 3 * PC, 3 * PC, fc="none", ec=OCHRE, lw=7, z=8)
        KC = 60
        KY = SY - 1.5 * KC
        cols = dcol(Wk, 2)
        for i in range(3):
            for j in range(3):
                x0, y0 = PX + (j + 0.5) * PC, PY + (i + 0.5) * PC
                kx, ky = KX + (j + 0.5) * KC, KY + (i + 0.5) * KC
                c.ax.plot([x0, kx], [y0, ky], color=cols[i][j], lw=2.6, zorder=1, alpha=0.9)
                c.ax.plot([kx, SX - 78], [ky, SY + (i - 1) * 18], color=cols[i][j], lw=2.6, zorder=1, alpha=0.9)
        grid(c, KX, KY, Wk, KC, fcs=cols, fmt=SG, fs=19, z=7)
        labels(c, KX + 1.5 * KC, KY, KY + 3 * KC, "kernel", r"$W$", r"$3 \times 3$", fs=26, gap=40)
        labels(c, PX + 3.5 * PC, PY, PY + 7 * PC, "convolutional unit", r"$X$", None, fs=28)
        z = int((X[:3, :3] * Wk).sum()) - 1
    else:
        grid(c, PX, PY, X, PC, fcs=fx, tc=tx, fmt="{:d}", fs=20)
        WC = 44
        KY = SY - 3.5 * WC
        cols = dcol(Wd, 2)
        for i in range(7):
            for j in range(7):
                x0, y0 = PX + (j + 0.5) * PC, PY + (i + 0.5) * PC
                c.ax.plot([x0, SX - 78], [y0, SY + (i - 3) * 9], color=cols[i][j], lw=1.6, zorder=1, alpha=0.75)
        grid(c, KX - 22, KY, Wd, WC, fcs=cols, fmt=SG, fs=13, z=5)
        labels(c, KX - 22 + 3.5 * WC, KY, KY + 7 * WC, "weights", r"$W$", r"$7 \times 7$", fs=26, gap=40)
        labels(c, PX + 3.5 * PC, PY, PY + 7 * PC, "fully connected unit", r"$X$", None, fs=28)
        z = int((X * Wd).sum()) - 1
    tail(c, SY, z)


def brace(c, x0, x1, y, top, bot, col=TEXT):
    xm = (x0 + x1) / 2
    c.ax.plot([x0, x0, x1, x1], [y, y + 18, y + 18, y], color=col, lw=2.4, zorder=6)
    c.ax.plot([xm, xm], [y + 18, y + 36], color=col, lw=2.4, zorder=6)
    c.text(xm, y + 75, top, fs=28, color=col)
    c.text(xm, y + 135, bot, fs=25, color=MUTED)


for braces in (False, True):
    c = Canvas(2360, 1470 if braces else 1230)
    row(c, 130, conv=False)
    row(c, 760, conv=True)
    if braces:
        yb = 1260
        brace(c, PX, SX + 80, yb, T("linear transformation: weighted sum + bias"), r"$\mathrm{gives}\ z\mathrm{,\ the\ pre}$-$\mathrm{activation}$")
        brace(c, G - 90, Hn + 70, yb, r"$\mathrm{non}$-$\mathrm{linear\ activation}\ \ g$", r"$\mathrm{gives}\ h\mathrm{,\ the\ activation}$")
    c.save("s4-fc-vs-conv-unit" + ("-braces" if braces else ""), OUT)
