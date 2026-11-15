"""s4-channels-in-out: a convolution layer with C_in = 3 input channels and C_out = 2 output channels.
Each output channel has its own kernel with one k x k slice per input channel; the slices slide,
multiply and are summed over all three channels into one feature map. Weight tensor (C_out, C_in, k, k)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from s34_common import Canvas, rect, harrow, tint, BLUE, PLUM, TEAL, MUTED, EDGE, ARROW_DARK, OUT


def stack(c, x, y, s, n, col, d, t0=0.12, lw=3.0, solid=False):
    """n squares of side s, back to front, each shifted by (-d, +d)."""
    for k in range(n - 1, -1, -1):
        fc = col if solid else tint(col, t0 + 0.12 * (n - 1 - k))
        rect(c, x - k * (-d), y - k * d, s, s, fc=fc, ec=col if not solid else EDGE, lw=lw, z=3 + (n - k))


c = Canvas(2000, 900)
# input: 3 channels
stack(c, 70, 330, 300, 3, BLUE, 34)
c.text(220, 700, r"$C_{\mathrm{in}} = 3$", fs=32)
# two kernels, each 3 slices
for (y, col, k) in [(150, PLUM, 1), (560, TEAL, 2)]:
    stack(c, 640, y, 120, 3, col, 20)
    c.text(700, y + 175, rf"$W_{{{k}}}:\ 3 \times k \times k$", fs=26, color=col)
    harrow(c, (420, 480 + (y - 355) * 0.45), (610, y + 60), color=ARROW_DARK, lw=3.6, head=28, rad=-0.15 if k == 1 else 0.15)
    harrow(c, (850, y + 60), (1120, y + 60), color=col, lw=4.6, head=30)
    c.text(985, y - 50, r"$\sum_{c=1}^{3}$", fs=28, color=col)
    rect(c, 1150, y - 20, 160, 160, fc=col, ec=col, lw=3, z=4)
    c.text(1230, y + 60, rf"$h_{{{k}}}$", fs=34, color="white", z=9)
    harrow(c, (1335, y + 60), (1560, 450 + (k - 1.5) * 90), color=ARROW_DARK, lw=3.6, head=28,
           rad=0.2 if k == 1 else -0.2)
# output: 2 channels
rect(c, 1630, 330, 270, 270, fc=TEAL, ec=EDGE, lw=3, z=3)
rect(c, 1590, 370, 270, 270, fc=PLUM, ec=EDGE, lw=3, z=4)
c.text(1745, 700, r"$C_{\mathrm{out}} = 2$", fs=32)
c.text(1000, 860, r"$W \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times k \times k} = \mathbb{R}^{2 \times 3 \times k \times k}$",
       fs=28, color=MUTED)
c.save("s4-channels-in-out", OUT)
