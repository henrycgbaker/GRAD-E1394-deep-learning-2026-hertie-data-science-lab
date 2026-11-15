"""s4-dense-vs-local-v2: one dense unit vs one convolutional unit, side by side, laid out on the same grid.
Left: a dense unit reads all 36 pixels of a 6 x 6 image, each through its own weight (36 blue lines of different
shades). Right: ONE convolutional unit (its 9 weights = a 3 x 3 kernel, blue) applied to three windows in turn;
the same 9 shades repeat at every window. Both panels share grid size, top line, node height and node offset.
Text below each panel carries the numbers from the previous slide (12,288 weights per dense unit for our tile)."""
from s4_web_common import *
from matplotlib.patches import Circle

rng = np.random.default_rng(3)
IMG = rng.uniform(0.25, 0.95, (6, 6))
WD = rng.uniform(0, 1, (6, 6))                 # dense weights, shown as shades
K = np.array([[0.2, 0.9, 0.5], [0.7, 0.3, 1.0], [0.4, 0.8, 0.1]])  # the conv kernel, shown as shades
C, R = 70, 46
W_, H_ = 3700, 1020
c = Canvas(W_, H_)
Y0 = 300                                      # grid top (both panels)
GX = [150, 2000]                              # grid left (both panels)
NOFF = 700                                    # node distance from grid right edge
YC = Y0 + 3 * C                               # node height = grid centre


def img(x0):
    fcs = [[tint("#222222", 0.2 + 0.7 * (1 - v)) for v in row] for row in IMG]
    grid(c, x0, Y0, IMG, C, fcs=fcs, show=False, ec=GRIDC, lw=1.0)


# ---- dense
x0 = GX[0]
img(x0)
nx = x0 + 6 * C + NOFF
for i in range(6):
    for j in range(6):
        p = (x0 + (j + .5) * C, Y0 + (i + .5) * C)
        col = tint(BLUE, 0.25 + 0.75 * WD[i, j])
        c.ax.plot([p[0], nx - R], [p[1], YC], color=col, lw=2.2, zorder=4)
        c.ax.plot([p[0]], [p[1]], "o", ms=5, color=col, zorder=5)
c.ax.add_patch(Circle((nx, YC), R, fc="white", ec=EDGE, lw=5, zorder=6))
cx = (x0 + nx + R) / 2
c.text(cx, 110, T("dense layer: one unit"), fs=40)
c.text(cx, 180, T("every pixel, its own weight"), fs=28, color=MUTED)
c.text(cx, Y0 + 6 * C + 90, r"$\mathrm{here:}\ 36\ \mathrm{weights}$", fs=30, color=MUTED)
c.text(cx, Y0 + 6 * C + 160, r"$\mathrm{our\ 64 \times 64\ RGB\ tile:}\ 12{,}288\ \mathrm{weights\ per\ unit}$", fs=30)
c.text(cx, Y0 + 6 * C + 225, r"$\times\ 1{,}000\ \mathrm{units} \approx 12.3\ \mathrm{million}$", fs=30)

# ---- conv
x0 = GX[1]
img(x0)
nx = x0 + 6 * C + NOFF
wins = [(0, 0), (1, 2), (3, 1)]
for k, (wi, wj) in enumerate(wins):
    rect(c, x0 + wj * C, Y0 + wi * C, 3 * C, 3 * C, fc="none", ec=OCHRE, lw=5 if k == 0 else 3.5, z=7,
         ls="-" if k == 0 else (0, (5, 3)))
    for a in range(3):
        for b in range(3):
            p = (x0 + (wj + b + .5) * C, Y0 + (wi + a + .5) * C)
            col = tint(BLUE, 0.25 + 0.75 * K[a, b])
            c.ax.plot([p[0], nx - R], [p[1], YC], color=col, lw=2.4 if k == 0 else 1.6, zorder=4,
                      alpha=1 if k == 0 else 0.6, ls="-" if k == 0 else (0, (5, 3)))
            c.ax.plot([p[0]], [p[1]], "o", ms=5, color=col, zorder=5)
c.ax.add_patch(Circle((nx, YC), R, fc="white", ec=EDGE, lw=5, zorder=6))
# the 9 weights, drawn as the kernel next to the unit
KC = 34
kx, ky = nx + R + 40, YC - 1.5 * KC
grid(c, kx, ky, K, KC, fcs=[[tint(BLUE, 0.25 + 0.75 * v) for v in row] for row in K], show=False, lw=1.0)
c.text(kx + 1.5 * KC, ky + 3 * KC + 35, r"$W$", fs=28, color=BLUE)
cx = (x0 + nx + R) / 2
c.text(cx, 110, T("convolution: one unit"), fs=40)
c.text(cx, 180, T("one kernel, slid from window to window"), fs=28, color=MUTED)
c.text(cx, Y0 + 6 * C + 90, r"$\mathrm{3\ of\ its\ 16\ windows\ shown,\ the\ same\ 9\ weights\ at\ each}$", fs=30, color=MUTED)
c.text(cx, Y0 + 6 * C + 160, r"$\mathrm{our\ 64 \times 64\ RGB\ tile:}\ 3 \times 9 = 27\ \mathrm{weights\ per\ unit}$", fs=30)
c.text(cx, Y0 + 6 * C + 225, r"$\mathrm{whatever\ the\ image\ size}$", fs=30)
c.save("s4-dense-vs-local-v2", OUT)
