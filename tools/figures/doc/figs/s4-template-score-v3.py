"""s4-template-score-v3: three 3x3 patches of the image X (each shown as a window of a larger, greyed-out grid),
each scored against the kernel W, which now sits on the far right (X first, then W, as in X * W).
Titles: '3x3 patches of the image X' over the patches, a blue 'kernel W' over the kernel; patch names centred on
their grids; no bottom labels except 'score'."""
from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
patches = [("vertical line", np.array([[0, 1, 0]] * 3)),
           ("flat", np.ones((3, 3), int)),
           ("horizontal line", np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))]
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
c = Canvas(2700, 640)
CELL, TY = 74, 330
GH = "#c9ccd1"
for k, (name, P) in enumerate(patches):
    x = 160 + k * 640
    # the larger matrix the patch comes from: one faded ring of cells around it
    for i in range(-1, 4):
        for j in range(-1, 4):
            if 0 <= i < 3 and 0 <= j < 3:
                continue
            rect(c, x + j * CELL, TY + i * CELL, CELL, CELL, fc="#f1f2f4", ec=GH, lw=1.4, z=1, ls=(0, (2, 3)))
    fx, tx = grey_cells(P, 0, 1)
    grid(c, x, TY, P, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=26)
    c.text(x + 1.5 * CELL, TY - CELL - 45, T(name), fs=28)
    s = int((P * W).sum())
    c.text(x + 4 * CELL + 70, TY + 1.5 * CELL, r"$\to$", fs=40)
    c.text(x + 4 * CELL + 70, TY + 1.5 * CELL - 50, r"$\cdot\,W$", fs=26, color=BLUE)
    sx = x + 4 * CELL + 190
    best = s == max(int((p * W).sum()) for _, p in patches)
    rect(c, sx - 55, TY + 1.5 * CELL - 55, 110, 110, fc=pcol([[max(s, 0)]], 6)[0][0], ec=OCHRE if best else GRIDC,
         lw=6 if best else 2, z=3)
    c.text(sx, TY + 1.5 * CELL, rf"${s}$", fs=36, z=6)
    c.text(sx, TY + 1.5 * CELL + 95, T("score"), fs=23, color=MUTED)
# group title over the patches
c.text(160 + 640 + 1.5 * CELL + 60, 75, r"$3 \times 3\ \mathrm{windows\ of\ the\ image}\ X$", fs=32)
c.ax.plot([150, 2000], [118, 118], color=MUTED, lw=2)
# the kernel, far right
KX = 2230
c.ax.plot([KX - 90, KX - 90], [150, 560], color=GH, lw=2)
grid(c, KX, TY, W, CELL, fcs=kcol(W), fmt=SG, fs=23)
c.text(KX + 1.5 * CELL, 75, r"$\mathrm{kernel}\ W$", fs=32, color=BLUE)
c.ax.plot([KX - 40, KX + 3 * CELL + 40], [118, 118], color=BLUE, lw=2)
c.save("s4-template-score-v3", OUT)
