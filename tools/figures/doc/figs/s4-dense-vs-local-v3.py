"""s4-dense-vs-local-v3: as v2, but the conv unit is drawn sliding: the same unit at three window positions
(three of its 16 positions; earlier ones pale and dashed, the current one solid), with a curved arrow between successive positions;
no kernel inset; conv count 9 weights per unit; dense count 12,288 weights per unit.
v2 note: one dense unit vs one convolutional unit, side by side, laid out on the same grid.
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
W_, H_ = 3800, 950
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
c.text(cx, Y0 + 6 * C + 110, r"$12{,}288\ \mathrm{weights\ per\ unit}$", fs=30)

# ---- conv: one unit, sliding
x0 = GX[1]
img(x0)
nx = x0 + 6 * C + NOFF
wins = [(0, 0), (0, 3), (3, 3)]               # three of its 16 positions
NY = [Y0 + 0.5 * C, Y0 + 3 * C, Y0 + 5.5 * C]  # the unit at each position (top = first)
alph = [0.45, 0.7, 1.0]
for k, ((wi, wj), ny, al) in enumerate(zip(wins, NY, alph)):
    cur = k == len(wins) - 1
    ls = "-" if cur else (0, (5, 3))
    rect(c, x0 + wj * C, Y0 + wi * C, 3 * C, 3 * C, fc="none", ec=OCHRE, lw=6 if cur else 4.5, z=3.5 + k, ls=ls)
    c.ax.patches[-1].set_alpha(0.55 + 0.45 * al)
    c.text(x0 + wj * C + 22, Y0 + wi * C + 26, rf"${k + 1}$", fs=24, color=TEXT, z=20)
    c.text(nx, ny, rf"${k + 1}$", fs=28, color=TEXT if cur else MUTED, z=20)
    for a_ in range(3):
        for b_ in range(3):
            p = (x0 + (wj + b_ + .5) * C, Y0 + (wi + a_ + .5) * C)
            col = tint(BLUE, 0.25 + 0.75 * K[a_, b_])
            c.ax.plot([p[0], nx - R], [p[1], ny], color=col, lw=2.6 if cur else 1.6, zorder=4 + k, alpha=al, ls=ls)
    c.ax.add_patch(Circle((nx, ny), R, fc="white", ec=EDGE, lw=5 if cur else 3, zorder=10 + k, alpha=1 if cur else al,
                          ls=ls))
for k in range(len(NY) - 1):
    harrow(c, (nx + R + 25, NY[k] + 15), (nx + R + 25, NY[k + 1] - 15), color=MUTED, lw=3, head=22, rad=-0.45)
c.text(nx + R + 150, (NY[0] + NY[-1]) / 2, T("slide"), fs=28, color=MUTED, ha="left")
cx = (x0 + nx + R) / 2
c.text(cx, 110, T("convolutional layer: one unit"), fs=40)
c.text(cx, 180, T("the same unit, slid from window to window"), fs=28, color=MUTED)
c.text(cx, Y0 + 6 * C + 110, r"$9\ \mathrm{weights\ per\ unit,\ reused\ at\ every\ window}$", fs=30)
c.text(cx, Y0 + 6 * C + 175, r"$\mathrm{whatever\ the\ image\ size}$", fs=30)
c.save("s4-dense-vs-local-v3", OUT)
