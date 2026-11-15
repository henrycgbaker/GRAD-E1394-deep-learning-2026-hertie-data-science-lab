"""s4-kernel-slide: a 3x3 kernel W slides over a 5x5 image X (stride 1, no padding);
each position gives one number of the 3x3 feature map X * W (cross-correlation).
Writes an animated GIF (one frame per position) plus a static PNG/SVG of the last frame."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
from PIL import Image
from s34_common import (Canvas, grid, grey_cells, rect, tint, BLUE, TERRA, OCHRE, MUTED, TEXT, OUT)

X = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]])
W = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
Y = np.array([[(X[i:i + 3, j:j + 3] * W).sum() for j in range(3)] for i in range(3)])
CELL = 110
XX, XY = 60, 120            # image top-left
WX, WY = 860, 230           # kernel
YX, YY = 1440, 230          # output
SIGN = lambda v: f"{v:+d}" if v else "0"


def kernel_colours(K):
    return [[tint(TERRA, 0.18 * 3 * abs(v)) if v > 0 else tint(BLUE, 0.18 * 3 * abs(v)) if v < 0 else "white" for v in row] for row in K]


def frame(step, fname):
    c = Canvas(1930, 860)
    fx, tx = grey_cells(X, 0, 1)
    grid(c, XX, XY, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=34)
    fw, tw = grey_cells(W, -1, 1)                      # greyscale: -1 black, 0 mid-grey, +1 white
    grid(c, WX, WY, W, CELL, fcs=fw, tc=tw, fmt=SIGN, fs=27)
    done = [[k <= step for k in range(3 * i, 3 * i + 3)] for i in range(3)]
    gy, ty = grey_cells(Y, -3, 3)                      # same idea: -3 black, 0 mid-grey, +3 white
    fy = [[gy[i][j] if done[i][j] else "white" for j in range(3)] for i in range(3)]
    grid(c, YX, YY, Y, CELL, fcs=fy, fs=34, outline="#9aa3ad", outline_lw=1.6,
         tc=[[ty[i][j] if done[i][j] else "white" for j in range(3)] for i in range(3)])
    i, j = divmod(step, 3)
    rect(c, XX + j * CELL, XY + i * CELL, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=8, z=8)
    rect(c, YX + j * CELL, YY + i * CELL, CELL, CELL, fc="none", ec=OCHRE, lw=8, z=8)
    c.text(XX + 2.5 * CELL, XY + 5 * CELL + 70, r"$X$", fs=40)
    c.text(XX + 2.5 * CELL, XY + 5 * CELL + 132, r"$5 \times 5$", fs=25, color=MUTED)
    c.text(XX + 2.5 * CELL, XY - 50, r"$\mathrm{image}$", fs=32)
    c.text(WX + 1.5 * CELL, WY + 3 * CELL + 70, r"$W$", fs=40)
    c.text(WX + 1.5 * CELL, WY + 3 * CELL + 132, r"$3 \times 3$", fs=25, color=MUTED)
    c.text(WX + 1.5 * CELL, WY - 50, r"$\mathrm{kernel}$", fs=32)
    c.text(YX + 1.5 * CELL, YY + 3 * CELL + 70, r"$X \star W$", fs=40)
    c.text(YX + 1.5 * CELL, YY + 3 * CELL + 132, r"$3 \times 3$", fs=25, color=MUTED)
    c.text(YX + 1.5 * CELL, YY - 50, r"$\mathrm{feature\ map}$", fs=32)
    c.text((XX + 5 * CELL + WX) / 2, WY + 1.5 * CELL, r"$\star$", fs=56)
    c.text((WX + 3 * CELL + YX) / 2, WY + 1.5 * CELL, r"$=$", fs=56)
    c.save(fname, OUT)


tmp = os.path.join(OUT, "_s4_kernel_slide_v5_frames")
os.makedirs(tmp, exist_ok=True)
frames = []
for s in range(9):
    stem = f"s4-kernel-slide-v5-{s}"
    frame(s, stem)
    os.replace(f"{OUT}/{stem}.png", f"{tmp}/{s}.png")
    os.remove(f"{OUT}/{stem}.svg")
    frames.append(Image.open(f"{tmp}/{s}.png").convert("RGB").resize((1200, 535), Image.LANCZOS))
frames[0].save(f"{OUT}/s4-kernel-slide-v5.gif", save_all=True, append_images=frames[1:],
               duration=[900] * 8 + [2200], loop=0)
frame(8, "s4-kernel-slide-v5")
print(Y)
