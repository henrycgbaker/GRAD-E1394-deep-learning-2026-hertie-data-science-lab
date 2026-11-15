"""s4-template-score-v5: v4 with the kernel W moved back to the left (W, a dot sign, then the three windows), and on the shared red/white/blue scale. v4: as v3, but each 3x3 patch sits inside two fading rings of the larger image X, with the
surrounding cells filled in (greyed numbers continuing each patch's pattern), and a dot-product sign on the left of
the kernel W (X first, then W)."""
from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
N = 7
big = {"vertical line": np.tile([0, 0, 0, 1, 0, 0, 0], (N, 1)),
       "flat": np.ones((N, N), int),
       "horizontal line": np.tile(np.array([0, 0, 0, 1, 0, 0, 0])[:, None], (1, N))}
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
c = Canvas(2900, 760)
CELL, TY = 58, 380                 # TY = top of the 3x3 patch
FACE = {1: "#eceef1", 2: "#f8f9fa"}
TXT = {1: "#9a9ea6", 2: "#d4d6da"}
EDG = {1: "#c3c7cd", 2: "#e3e5e8"}
for k, name in enumerate(("vertical line", "flat", "horizontal line")):
    B = big[name]
    x = 720 + k * 730                # left of the 3x3 patch
    for i in range(N):
        for j in range(N):
            d = max(abs(i - 3), abs(j - 3)) - 1      # 0 inside the patch, 1 first ring, 2 second ring
            if d <= 0:
                continue
            cx, cy = x + (j - 2) * CELL, TY + (i - 2) * CELL
            rect(c, cx, cy, CELL, CELL, fc=FACE[d], ec=EDG[d], lw=1.3, z=1, ls=(0, (2, 3)))
            c.text(cx + CELL / 2, cy + CELL / 2, rf"${B[i, j]}$", fs=19, color=TXT[d], z=2)
    P = B[2:5, 2:5]
    fx, tx = grey_cells(P, 0, 1)
    grid(c, x, TY, P, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=24)
    c.text(x + 1.5 * CELL, TY - 2 * CELL - 40, T(name), fs=28)
    s = int((P * W).sum())
    ax_ = x + 5 * CELL + 70
    c.text(ax_, TY + 1.5 * CELL, r"$\to$", fs=40)
    sx = ax_ + 120
    best = s == 6
    rect(c, sx - 52, TY + 1.5 * CELL - 52, 104, 104, fc=dcol([[s]], 6)[0][0], ec=OCHRE if best else GRIDC,
         lw=6 if best else 2, z=3)
    c.text(sx, TY + 1.5 * CELL, rf"${s}$", fs=34, z=6)
    c.text(sx, TY + 1.5 * CELL + 90, T("score"), fs=22, color=MUTED)
c.text(720 + 730 + 1.5 * CELL, 70, r"$3 \times 3\ \mathrm{windows\ of\ the\ image}\ X$", fs=32)
c.ax.plot([600, 2770], [112, 112], color=MUTED, lw=2)
KX = 110
c.ax.plot([480, 480], [170, 680], color="#c9ccd1", lw=2)
c.text(KX + 3 * (CELL + 8) + 75, TY + 1.5 * CELL, r"$\cdot$", fs=90)
grid(c, KX, TY, W, CELL + 8, fcs=dcol(W, 2), fmt=SG, fs=21)
c.text(KX + 1.5 * (CELL + 8), 70, r"$\mathrm{kernel}\ W$", fs=32, color=BLUE)
c.ax.plot([KX - 30, KX + 3 * (CELL + 8) + 30], [112, 112], color=BLUE, lw=2)
c.save("s4-template-score-v5", OUT)
