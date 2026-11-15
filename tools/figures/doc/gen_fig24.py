"""
Single-hidden-layer network (companion notes Fig. 2.4 style) in the standard NN look.

  python gen_fig24.py [outdir]
Writes:
  s1-net-single-hidden.png/.svg        d inputs, H hidden units, 1 output; one path highlighted
  s1-net-single-hidden-k.png/.svg      same, plus a second (red) output unit for K-class heads
  s1-net-and-matrices.png              network beside the matrix picture (needs --combo BASE.png)
"""
import sys
import numpy as np
from nn_style import Canvas, ARROW_DARK, TEXT

OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "."
LIGHT = "#bdbdbd"
RED = "#b3302f"

W, H = 1003, 888
R = 76
OUT_C = (440, 140)
HID = [(130, 470), (440, 470), (740, 470)]
INP = [(130, 790), (440, 790), (740, 790)]   # same x as HID: vertical arrows
B2 = (900, 415)   # bias into the output
B1 = (900, 745)   # bias into the hidden layer
RB = 50


def squares(c, x, y):
    for dx in (-30, 0, 30):
        c.ax.plot([x + dx], [y], "s", ms=7.5, color="#555555", zorder=4)


def base(c, extra_output=False):
    # light connections
    for i, s in enumerate(INP):
        for j, t in enumerate(HID):
            if not (i == 1 and j == 1):
                c.arrow(s, t, R, R, color=LIGHT, lw=3.4, head=26)
    for j, t in enumerate(HID):
        if j != 1:
            c.arrow(B1, t, RB, R, color=LIGHT, lw=3.4, head=26)
    for j, s in enumerate(HID):
        if j != 1:
            c.arrow(s, OUT_C, R, R, color=LIGHT, lw=3.4, head=26)
    # highlighted path: x_j -> h_i -> f, plus the two biases
    d = dict(color=ARROW_DARK, lw=6.5, head=34, z=2)
    c.arrow(INP[1], HID[1], R, R, **d)
    c.arrow(HID[1], OUT_C, R, R, **d)
    c.arrow(B1, HID[1], RB, R, **d)
    c.arrow(B2, OUT_C, RB, R, **d)
    # nodes
    for p, lab in zip(INP, [r"$x_1$", r"$x_j$", r"$x_d$"]):
        c.node(p, R - 2, label=lab, fs=40)
    for p in HID:
        c.node(p, R, icon="sigmoid")
    c.node(OUT_C, R, icon="sigmoid")
    for p in (B1, B2):
        c.node(p, RB, label="1", fs=30, label_color="#777777")
    for y in (HID[0][1], INP[0][1]):
        squares(c, 285, y - 4)
        squares(c, 590, y - 4)
    # labels
    c.text(575, 68, r"$f(\mathbf{x})$", fs=40)
    c.text(815, 262, r"$b^{(2)}$", fs=40)
    c.text(508, 322, r"$w_i^{(2)}$", fs=40)
    c.text(572, 415, r"$h(\mathbf{x})_i$", fs=24)
    c.text(868, 618, r"$b_i^{(1)}$", fs=40)
    c.text(548, 640, r"$W_{i,j}^{(1)}$", fs=40)


def single():
    c = Canvas(W, H)
    base(c)
    c.save("s1-net-single-hidden", OUT)


def multiclass():
    c = Canvas(W + 40, H)
    base(c)
    f2 = (770, 125)
    c.node(f2, R, icon="sigmoid", lw=7, ec=RED, icon_color=RED)
    for s, rs in [(HID[0], R), (HID[1], R), (HID[2], R), (B2, RB)]:
        c.arrow(s, f2, rs, R, color=RED, lw=5.0, head=28, z=6)
    c.text(960, 55, r"$f_2(x)$", fs=34, color=RED)
    c.text(546, 84, r"$_1$", fs=32, color=RED)           # red 1 of f_1
    c.text(548, 352, r"$_k$", fs=32, color=RED)          # red k of w_ik
    c.text(838, 318, r"$_k$", fs=32, color=RED)          # red k of b_k
    c.save("s1-net-single-hidden-k", OUT)


if __name__ == "__main__":
    single()
    multiclass()
    print("wrote", OUT)
