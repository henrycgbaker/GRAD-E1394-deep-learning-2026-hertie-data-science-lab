"""s4-web-padding-stride (after vdumoulin/conv_arithmetic): where the kernel may stand decides the output size.
Each panel: input below (padding cells white, dashed), the kernel's footprint at one position (blue), the output above
(plum) with the cell that footprint writes (gold). Positions the kernel visits are marked by dots on the input."""
from s4_web_common import *

CELL = 64


def panel(c, x0, title, n, pad, stride, pos, ybase=930):
    N = n + 2 * pad
    m = (N - 3) // stride + 1
    # input (with padding ring)
    yi = ybase - N * CELL
    for i in range(N):
        for j in range(N):
            inside = pad <= i < N - pad and pad <= j < N - pad
            rect(c, x0 + j * CELL, yi + i * CELL, CELL, CELL, fc=tint("#777777", 0.35) if inside else "white",
                 ec=GRIDC, lw=1.6, z=2, ls="-" if inside else (0, (3, 3)))
    rect(c, x0 + pad * CELL, yi + pad * CELL, n * CELL, n * CELL, fc="none", ec=EDGE, lw=3, z=4)
    # where the kernel's centre can stand: one dot per output cell
    for a in range(m):
        for b in range(m):
            c.ax.add_patch(Circle((x0 + (b * stride + 1.5) * CELL, yi + (a * stride + 1.5) * CELL), 6,
                                  fc=EDGE, ec="none", zorder=6))
    # the kernel footprint at one position
    pi, pj = pos
    fx, fy = x0 + pj * stride * CELL, yi + pi * stride * CELL
    rect(c, fx, fy, 3 * CELL, 3 * CELL, fc=tint(BLUE, 0.45), ec=BLUE, lw=4, z=5)
    c.ax.patches[-1].set_alpha(0.75)
    # output, centred above
    ox = x0 + (N - m) * CELL / 2
    oy = 150
    for i in range(m):
        for j in range(m):
            rect(c, ox + j * CELL, oy + i * CELL, CELL, CELL, fc=tint(PLUM, 0.35), ec=GRIDC, lw=1.6, z=2)
    rect(c, ox, oy, m * CELL, m * CELL, fc="none", ec=EDGE, lw=3, z=4)
    rect(c, ox + pj * CELL, oy + pi * CELL, CELL, CELL, fc=tint(OCHRE, 0.6), ec=OCHRE, lw=5, z=6)
    for (p, q) in (((fx, fy), (ox + pj * CELL, oy + (pi + 1) * CELL)),
                   ((fx + 3 * CELL, fy), (ox + (pj + 1) * CELL, oy + (pi + 1) * CELL))):
        c.ax.plot([p[0], q[0]], [p[1], q[1]], color=OCHRE, lw=2.4, zorder=7)
    xc = x0 + N * CELL / 2
    c.text(xc, 80, T(title), fs=30)
    c.text(xc, ybase + 50, rf"${n} \times {n} \;\to\; {m} \times {m}$", fs=26, color=MUTED)


c = Canvas(2250, 1020)
panel(c, 60, "no padding", 4, 0, 1, (0, 1))
panel(c, 790, "padding 1", 4, 1, 1, (0, 0))
panel(c, 1520, "padding 1, stride 2", 5, 1, 2, (1, 1))
c.save("s4-web-padding-stride", OUT)
