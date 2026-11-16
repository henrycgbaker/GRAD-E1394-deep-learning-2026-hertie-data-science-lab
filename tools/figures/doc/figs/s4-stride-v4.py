"""s4-stride-v4: v3 split into three separate figures (s4-stride-v4-s1/-s2/-s3) for click-through; map titled pre-activation map Z.
v3 note: as v2 with the s = n label at the far left, on the same row as the grids.
v2 note: stride on a bigger image, three panels stacked: s = 1, s = 2, s = 3 (label at the top of each).
7 x 7 image (0/1, a bright block from row 3 down, 5 columns wide), the same 3 x 3 horizontal-edge kernel, no padding.
  s = 1 -> 5 x 5 map; s = 2 -> 3 x 3; s = 3 -> 2 x 2 (the last column and row of the image are never reached).
In each panel the first window is gold and the next one teal, with an arrow for the jump of s pixels; the two matching map cells are outlined in the same colours.
Image grey, kernel and maps on the shared diverging scale (red +, white 0, blue -)."""
from s4_web_common import *

N = 7
X = np.zeros((N, N), int)
X[2:, :5] = 1
W = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
C, KC, MC = 78, 78, 78
PH = 890
LIM = 3
for r, s in enumerate((1, 2, 3)):
    c = Canvas(2250, PH + 40)
    y0 = 60
    Y = corr(X, W, stride=s)
    M = Y.shape[0]
    ix, iy = 420, y0 + 130
    c.text(90, iy + N * C / 2, rf"$s = {s}$", fs=46, ha="left")
    fx, tx = grey_cells(X, 0, 1)
    grid(c, ix, iy, X, C, fcs=fx, tc=tx, fmt="{:d}", fs=26)
    labels(c, ix + N * C / 2, iy, iy + N * C, None, r"$X$", rf"${N} \times {N}$", fs=30)
    c.text(ix + N * C / 2, iy - 100, T("image"), fs=30)
    rect(c, ix, iy, 3 * C, 3 * C, fc="none", ec=OCHRE, lw=7, z=10)
    rect(c, ix + s * C, iy, 3 * C, 3 * C, fc="none", ec=TEAL, lw=7, z=9)
    harrow(c, (ix + 1.5 * C, iy - 32), (ix + (s + 1.5) * C, iy - 32), color=MUTED, lw=3, head=20)
    xs = ix + N * C + 110
    my = iy + N * C / 2
    c.text(xs, my, r"$\star$", fs=54)
    kx = xs + 110
    grid(c, kx, my - 1.5 * KC, W, KC, fcs=dcol(W, 1.6), fmt=SG, fs=24)
    labels(c, kx + 1.5 * KC, my - 1.5 * KC, my + 1.5 * KC, "kernel", r"$W$", r"$3 \times 3$", fs=30)
    xe = kx + 3 * KC + 110
    c.text(xe, my, r"$=$", fs=54)
    mx = xe + 110
    grid(c, mx, my - M * MC / 2, Y, MC, fcs=dcol(Y, LIM), fmt=SG, fs=24)
    rect(c, mx, my - M * MC / 2, MC, MC, fc="none", ec=OCHRE, lw=7, z=10)
    rect(c, mx + MC, my - M * MC / 2, MC, MC, fc="none", ec=TEAL, lw=7, z=9)
    labels(c, mx + M * MC / 2, my - M * MC / 2, my + M * MC / 2, r"$\mathrm{pre}$-$\mathrm{activation\ map}$", r"$Z$", rf"${M} \times {M}$",
           fs=30)
    pass  # dkey(c, 2020, y0 + 30)
    c.save(f"s4-stride-v4-s{s}", OUT)
