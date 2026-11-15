"""s4-smallcnn-arch3d: SmallCNN redrawn in the arch3d style of the LeNet / AlexNet / VGG figures (stacks of feature
maps, one gold window traced from stage to stage), replacing the block drawing whose arrow labels overlapped.
Operation above each stage, shape (C x H x W) below. Stages follow the code line by line:
  input 3x32x32 -> conv 3x3 + ReLU 32x32x32 -> max pool 32x16x16 -> conv 3x3 + ReLU 64x16x16 -> max pool 64x8x8
  -> global avg pool 64 -> linear n_classes."""
from s4_arch3d import *

A = Arch(2950, 700, 32, smax=320, smin=110)
A.stack(3, 32, "input", kind="input")
A.stack(32, 32, "conv 3×3 + ReLU", window=3, gap=150)
A.stack(32, 16, "max pool", window=2, gap=150)
A.stack(64, 16, "conv 3×3 + ReLU", window=3, gap=150)
A.stack(64, 8, "max pool", window=2, gap=190)
c = A.c
px, py, pa, _ = A.prev
last = (px, py, pa, pa)
for top, bot, h in (("global avg pool", r"$64$", 230), ("linear", r"$n_{\mathrm{classes}}$", 120)):
    x0, y0, w = A.x, A.cy - h / 2, 36
    lx, ly, lw_, lh = last
    c.ax.plot([lx + lw_, x0], [ly, y0], color=MUTED, lw=1.8, zorder=1)
    c.ax.plot([lx + lw_, x0], [ly + lh, y0 + h], color=MUTED, lw=1.8, zorder=1)
    rect(c, x0, y0, w, h, fc=tint("#888888", 0.25), ec=EDGE, lw=2, z=5)
    A.labels(x0 + w / 2, y0, y0 + h, top, bot)
    last = (x0, y0, w, h)
    A.x += w + 230
A.save("s4-smallcnn-arch3d")
