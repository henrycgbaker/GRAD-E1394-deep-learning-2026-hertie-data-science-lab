"""s4-tile-to-dense-v4: as v3 with the row-to-input dashed lines in black and darker (they are the point).
v3 note: s4-tile-to-dense: the tile-to-row bridge joined to the S2 network diagram, to show what 'one dense layer on the
tile' means. Bottom: the tile X, flattened to the row x (1 x 12,288, R/G/B stretches as in s4-tile-to-row).
Middle: every number in that row becomes one input node (three drawn: the first, one in the middle, the last).
Top: a hidden layer of 1,000 units, every input wired to every unit (the blue W(1) arrows of the S2 diagram).
The counts sit beside each layer; the punchline (12,288 x 1,000 weights) beside W(1)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from s34_common import Canvas, rect, harrow, tint, BLUE, TEAL, TERRA, SAGE, OCHRE, MUTED, TEXT, EDGE, OUT, RED
from matplotlib.patches import Circle

TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
c = Canvas(3000, 1980)
R = 72
XS = [900, 1600, 2300]                       # x_1, x_j, x_d (and h_1, h_k, h_1000)
YI, YH, YO = 1400, 870, 330
# --- the row x --------------------------------------------------------------------------------
S0, L, SY, SH = 700, 1800, 1740, 46
seg = L / 3
for k, col in enumerate((TERRA, SAGE, BLUE)):
    v = TILE[:, :, k].reshape(1, -1) / 255.0
    cm = LinearSegmentedColormap.from_list(str(k), ["#111111", tint(col, 0.9), "white"])
    c.ax.imshow(v, cmap=cm, vmin=0, vmax=1, aspect="auto",
                extent=(S0 + k * seg, S0 + (k + 1) * seg, SY + SH / 2, SY - SH / 2), zorder=2,
                interpolation="nearest")
rect(c, S0, SY - SH / 2, L, SH, fc="none", lw=2.5, z=3)
c.text(S0 + L / 2, SY + SH / 2 + 50, r"$\mathbf{x}\ \ (1 \times 12{,}288)$", fs=28, color=MUTED)
# --- the tile, flattened into it -------------------------------------------------------------
T0, TS = 110, 300
c.ax.imshow(TILE, extent=(T0, T0 + TS, SY + TS / 2, SY - TS / 2), zorder=2, interpolation="nearest")
rect(c, T0, SY - TS / 2, TS, TS, fc="none", lw=2.5, z=3)
c.text(T0 + TS / 2, SY + TS / 2 + 45, r"$X\ \ (3 \times 64 \times 64)$", fs=26, color=MUTED)
harrow(c, (T0 + TS + 30, SY), (S0 - 30, SY), lw=3.4)
c.text((T0 + TS + S0) / 2, SY - 40, r"$\mathrm{flatten}$", fs=26)
# --- each number in the row -> one input node ------------------------------------------------
pos = [S0 + 4, S0 + L / 2, S0 + L - 4]      # first, a middle one, last
for xs, xp in zip(XS, pos):
    c.ax.plot([xp, xs], [SY - SH / 2, YI + R], color="#111111", lw=3.2, zorder=1, ls=(0, (6, 4)))
    rect(c, xp - 4, SY - SH / 2 - 6, 8, SH + 12, fc="#111111", ec="#111111", lw=1, z=5)
# many faint lines: every column of the row feeds the input layer
for t in np.linspace(0, 1, 70):
    xp = S0 + 4 + t * (L - 8)
    xs = XS[0] + t * (XS[-1] - XS[0])
    c.ax.plot([xp, xs], [SY - SH / 2, YI + R * 0.9], color="#555555", lw=1.3, zorder=0.5,
              ls=(0, (3, 3)))
# --- dense wiring: every input to every unit -------------------------------------------------
for xa in XS:
    for xb in XS:
        c.arrow((xa, YI), (xb, YH), rp=R, rq=R, color=BLUE, lw=3.4)
# --- nodes --------------------------------------------------------------------------------------
for xs, lab in zip(XS, (r"$x_1$", r"$x_j$", r"$x_d$")):
    c.node((xs, YI), r=R, label=lab, fs=38)
for xs in XS:
    c.node((xs, YH), r=R, icon="sigmoid", icon_color=RED)
for y in (YI, YH):
    for a, b in zip(XS[:-1], XS[1:]):
        c.dots((a + b) / 2, y, fs=30)
c.text(XS[-1] + 130, YI, r"$d = 12{,}288\ \mathrm{inputs}$", fs=27, color=MUTED, ha="left")
c.text(XS[-1] + 130, YH, r"$1{,}000\ \mathrm{units}$", fs=27, color=MUTED, ha="left")
c.text(560, (YI + YH) / 2 - 20, r"$\mathbf{W}^{(1)}$", fs=46, color=BLUE)
c.text(560, (YI + YH) / 2 + 50, r"$12{,}288 \times 1{,}000$", fs=25, color=MUTED)
c.text(560, (YI + YH) / 2 + 100, r"$\approx 12.3\ \mathrm{million\ weights}$", fs=25, color=MUTED)

# --- output layer, as in the S2 diagram ------------------------------------------------------------
for xs in XS:
    c.arrow((xs, YH), (XS[1], YO), rp=R, rq=R, color=TEAL, lw=3.4)
c.node((XS[1], YO), r=R, icon="identity", icon_color=RED)
c.text(XS[1] - R - 120, YO, r"$\mathrm{id}(\cdot)$", fs=38, color=RED)
c.text(XS[1], YO - R - 60, r"$f(\mathbf{x})$", fs=36, color=MUTED)
c.text(XS[0] + 120, (YH + YO) / 2 - 30, r"$\mathbf{w}^{(2)}$", fs=44, color=TEAL)
c.text(XS[0] - R - 110, YH, r"$g(\cdot)$", fs=38, color=RED)


def bias(x, y, col):
    a = np.array([x + R * 0.72 + 70, y + R * 0.72 + 40])
    b = np.array([x + R * 0.72, y + R * 0.72])
    c.ax.add_patch(Circle(a, 13, fc=col, ec="none", zorder=6))
    harrow(c, tuple(a), tuple(b + (a - b) / np.linalg.norm(a - b) * 4), color=col, lw=3.4, z=5)


for xs in XS:
    bias(xs, YH, BLUE)
bias(XS[1], YO, TEAL)
c.text(XS[-1] + R + 170, YH + R + 50, r"$\mathbf{b}^{(1)}$", fs=40, color=BLUE)
c.text(XS[1] + R + 170, YO + R + 30, r"$b^{(2)}$", fs=40, color=TEAL)
c.save("s4-tile-to-dense-v4", OUT)
