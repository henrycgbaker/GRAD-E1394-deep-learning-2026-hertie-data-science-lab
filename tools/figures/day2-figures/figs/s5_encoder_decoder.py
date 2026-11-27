"""S5 · Encoder–decoder bottleneck. The encoder RNN reads x_1..x_4; its final state is the
context c = h_4 (RED: the one fixed-size vector everything must squeeze through). The
decoder RNN writes y_1, y_2, y_3, ... and sees the source only through that same c,
reused at every output step (dashed). State paths in TERRA, as in the RNN figure."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.6, 4.3)
yh, yx, yy = 2.0, 0.55, 0.55
CW, CH = 0.78, 0.6
enc = [0.8, 2.0, 3.2, 4.4]
dec = [7.4, 8.6, 9.8]
ccx = 5.9

for k, x in enumerate(enc, start=1):
    box(ax, x, yh, CW, CH, rf"$h_{k}$", edge=INK, lw=2.0, size=BASE + 2)
    node(ax, x, yx, 0.26, rf"$x_{k}$", size=BASE + 1, lw=2.0)
    arrow(ax, (x, yx + 0.26), (x, yh - CH / 2), color=BLUE, lw=2.0, head=12)
    if k < 4:
        arrow(ax, (x + CW / 2, yh), (enc[k] - CW / 2, yh), color=TERRA, lw=2.4, head=14)
label(ax, 2.6, -0.1, "encoder reads the source", color=GREY, size=SMALL + 1)

# the bottleneck
arrow(ax, (enc[-1] + CW / 2, yh), (ccx - 0.6, yh), color=TERRA, lw=2.4, head=14)
accent_box(ax, ccx, yh, 1.2, 0.72, r"$c = h_4$", color=RED, size=BASE + 3, lw=2.8)
label(ax, ccx, yh - 0.62, "one fixed-size vector", color=RED, size=SMALL)
arrow(ax, (ccx + 0.6, yh), (dec[0] - CW / 2, yh), color=TERRA, lw=2.4, head=14)

for k, x in enumerate(dec, start=1):
    box(ax, x, yh, CW, CH, rf"$s_{k}$", edge=INK, lw=2.0, size=BASE + 2)
    node(ax, x, yy, 0.26, rf"$y_{k}$", size=BASE + 1, lw=2.0)
    arrow(ax, (x, yh - CH / 2), (x, yy + 0.26), color=PURPLE, lw=2.0, head=12)
    if k < 3:
        arrow(ax, (x + CW / 2, yh), (dec[k] - CW / 2, yh), color=TERRA, lw=2.4, head=14)
label(ax, dec[-1] + CW / 2 + 0.15, yh, r"$\ldots$  $\langle$eos$\rangle$", color=GREY,
      size=BASE, ha="left")
label(ax, 8.6, -0.1, "decoder writes the output", color=GREY, size=SMALL + 1)

# the same c fed to every decoder step
ytop = 3.35
line(ax, [ccx, ccx], [yh + 0.36, ytop], color=RED, lw=1.6, ls=(0, (4, 3)))
line(ax, [ccx, dec[-1]], [ytop, ytop], color=RED, lw=1.6, ls=(0, (4, 3)))
for x in dec:
    arrow(ax, (x, ytop), (x, yh + CH / 2), color=RED, lw=1.6, head=12, ls=(0, (4, 3)))
label(ax, (dec[0] + dec[-1]) / 2, ytop + 0.3, r"same $c$ at every step", color=RED,
      size=SMALL + 1)

save(fig, "s5_encoder_decoder")
