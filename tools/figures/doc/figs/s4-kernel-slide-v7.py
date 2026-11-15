"""s4-kernel-slide-v7: the sliding-kernel animation redone with the vertical-line template W (-1 +2 -1 in each row)
over the same 7x7 image used in s4-template-slide-numbers (one vertical and one horizontal line), so the animation and
the static numbers figure can be compared directly. Stride 1, no padding: 25 positions, a 5x5 feature map,
ReLU(X * W). One colour per object: image grey, kernel blue, map plum; the current window and cell gold."""
import os
from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
Y = np.maximum(corr(X, W), 0)
CELL = 84
XX, XY = 70, 150
WX, WY = 860, XY + 2 * CELL - 0
YX, YY = 1380, XY + CELL
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731


def frame(step, fname):
    c = Canvas(1930, 960)
    fx, tx = grey_cells(X, 0, 1)
    grid(c, XX, XY, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=26)
    grid(c, WX, WY, W, CELL, fcs=kcol(W), fmt=SG, fs=24)
    done = [[5 * i + j <= step for j in range(5)] for i in range(5)]
    fy = [[pcol([[Y[i, j]]], 6)[0][0] if done[i][j] else "white" for j in range(5)] for i in range(5)]
    grid(c, YX, YY, Y, CELL, fcs=fy, fs=28, tc=[[TEXT if done[i][j] else "white" for j in range(5)] for i in range(5)],
         fmt="{:d}")
    i, j = divmod(step, 5)
    rect(c, XX + j * CELL, XY + i * CELL, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=8, z=8)
    rect(c, YX + j * CELL, YY + i * CELL, CELL, CELL, fc="none", ec=OCHRE, lw=8, z=8)
    labels(c, XX + 3.5 * CELL, XY, XY + 7 * CELL, "image", r"$X$", r"$7 \times 7$")
    labels(c, WX + 1.5 * CELL, WY, WY + 3 * CELL, "template", r"$W$", r"$3 \times 3$")
    labels(c, YX + 2.5 * CELL, YY, YY + 5 * CELL, "feature map", r"$\mathrm{ReLU}(X \star W)$", r"$5 \times 5$")
    c.text((XX + 7 * CELL + WX) / 2, WY + 1.5 * CELL, r"$\star$", fs=56)
    c.text((WX + 3 * CELL + YX) / 2, WY + 1.5 * CELL, r"$=$", fs=56)
    c.save(fname, OUT)


tmp = os.path.join(OUT, "_s4_kernel_slide_v7_frames")
os.makedirs(tmp, exist_ok=True)
frames = []
for s in range(25):
    stem = f"s4-kernel-slide-v7-{s}"
    frame(s, stem)
    os.replace(f"{OUT}/{stem}.png", f"{tmp}/{s:02d}.png")
    os.remove(f"{OUT}/{stem}.svg")
    frames.append(Image.open(f"{tmp}/{s:02d}.png").convert("RGB").resize((1200, 597), Image.LANCZOS))
frames[0].save(f"{OUT}/s4-kernel-slide-v7.gif", save_all=True, append_images=frames[1:],
               duration=[650] * 24 + [2400], loop=0)
frame(24, "s4-kernel-slide-v7")
print(Y)
