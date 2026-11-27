"""S5 (v2: weights labelled W_xh, W_hh, W_hy as in the newer Day 2 figures): a recurrent cell drawn once with its loop, then unrolled over four steps.
Row-vector RNN: h_t = g(x_t W_xh + h_{t-1} W_hh + b), y_hat_t = h_t W_hy. Same weights at every step.
Colours: W_xh blue, W_hh (the recurrence, the key idea) terracotta, W_hy ochre; red = g inside the units."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyArrowPatch
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, seg

c = Canvas(2250, 820)
Y_X, Y_H, Y_Y = 700, 420, 140
R, RX = 62, 50
kw = dict(lw=5.0, head=30)

# ---- rolled cell (left)
XR = 200
c.arrow((XR, Y_X), (XR, Y_H), RX, R, color=BLUE, **kw)
c.arrow((XR, Y_H), (XR, Y_Y), R, R, color=OCHRE, **kw)
# self-loop on the right of the unit
cx, rl = XR + R + 40, 62                      # loop circle to the right of the unit
th = np.linspace(np.radians(140), np.radians(-140), 200)   # through the far (right) side
lx, ly = cx + rl * np.cos(th), Y_H - rl * np.sin(th)
c.ax.plot(lx[:-12], ly[:-12], color=TERRA, lw=5.0, solid_capstyle="round", zorder=1)
c.ax.add_patch(FancyArrowPatch((lx[-14], ly[-14]), (lx[-1], ly[-1]), arrowstyle="-|>",
                               mutation_scale=30, lw=5.0, color=TERRA, zorder=1, shrinkA=0, shrinkB=0))
c.node((XR, Y_X), RX, label=r"$x_t$", fs=30)
c.node((XR, Y_H), R, icon="sigmoid", icon_color=ACT)
c.node((XR, Y_Y), R, label=r"$\hat{y}_t$", fs=30)
c.text(XR - 70, (Y_X + Y_H) / 2, r"$W_{xh}$", fs=28, color=BLUE, ha="right")
c.text(XR - 70, (Y_H + Y_Y) / 2, r"$W_{hy}$", fs=28, color=OCHRE, ha="right")
c.text(cx + rl + 18, Y_H, r"$W_{hh}$", fs=28, color=TERRA, ha="left")
c.text(XR - 95, Y_H, r"$h_t$", fs=30, ha="right")

# ---- "unrolls to" arrow
c.text(571, Y_H, r"$\Longrightarrow$", fs=44, color=MUTED)            # moved right: W_hh is wider than W_h

# ---- unrolled (right)
xs = [960, 1260, 1560, 1860]
c.node((700, Y_H), 46, label=r"$h_0$", fs=26, lw=4)
prev = (700, 46)
for t, x in enumerate(xs):
    c.arrow((prev[0], Y_H), (x, Y_H), prev[1], R, color=TERRA, **kw)
    c.arrow((x, Y_X), (x, Y_H), RX, R, color=BLUE, **kw)
    c.arrow((x, Y_H), (x, Y_Y), R, R, color=OCHRE, **kw)
    prev = (x, R)
c.arrow((xs[-1], Y_H), (2180, Y_H), R, 0, color=TERRA, **kw)
for t, x in enumerate(xs):
    c.node((x, Y_X), RX, label=rf"$x_{{{t + 1}}}$", fs=30)
    c.node((x, Y_H), R, icon="sigmoid", icon_color=ACT)
    c.node((x, Y_Y), R, label=rf"$\hat{{y}}_{{{t + 1}}}$", fs=30)
    c.text(x + 92, Y_H + 72, rf"$h_{{{t + 1}}}$", fs=28)
    c.text(x - 150, Y_H - 42, r"$W_{hh}$", fs=24, color=TERRA)
    c.text(x - 70, (Y_X + Y_H) / 2, r"$W_{xh}$", fs=24, color=BLUE, ha="right")
    c.text(x - 70, (Y_H + Y_Y) / 2, r"$W_{hy}$", fs=24, color=OCHRE, ha="right")
c.save("d2-s5-rnn-unrolled-v2", OUT)
