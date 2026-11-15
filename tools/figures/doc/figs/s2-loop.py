"""The training loop (house style).
  s2-loop-cycle     the four steps as a cycle: forward (BLUE), loss (OCHRE), backward (TERRA), update (TEAL)
  s2-loop-pipeline  one example through the loop (after the companion-notes week-2 figure): an input x_i (a small
                    pixel grid stands in for the photo) -> the network f(x; theta) -> predicted class probabilities
                    y_hat_i -> loss L(y_hat_i, y_i); the backward arrow updates the weights."""
import numpy as np
from matplotlib.patches import Rectangle
from s1_common import Canvas, OUT, W, box, arr, tint, BLUE, TEAL, OCHRE, TERRA, MUTED, INK, ACT, LAYER

# ---------------- cycle
c = Canvas(1900, 1200)
B = {"forward": (950, 160, BLUE, r"$\hat{y} = f(x;\, \theta)$", "1 · forward"),
     "loss": (1560, 600, OCHRE, r"$\mathcal{L}(\hat{y},\, y)$", "2 · loss"),
     "backward": (950, 1040, TERRA, r"$\nabla_\theta \mathcal{L}$", "3 · backward"),
     "update": (340, 600, TEAL, r"$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}$", "4 · update")}
for k, (x, y, col, f, t) in B.items():
    box(c, x, y, 600, 220, ec=col, fc=tint(col, 0.12), lw=4.5, r=22)
    c.text(x, y - 42, W(t, bf=True), fs=32, color=col)
    c.text(x, y + 45, f, fs=30, color=INK)
kw = dict(color="#555555", lw=3.6, head=30)
arr(c, (1260, 140), (1560, 480), rad=-0.35, **kw)
arr(c, (1560, 720), (1260, 1060), rad=-0.35, **kw)
arr(c, (640, 1060), (340, 720), rad=-0.35, **kw)
arr(c, (340, 480), (640, 140), rad=-0.35, **kw)
c.text(950, 600, W("repeat for every batch"), fs=26, color=MUTED)
c.save("s2-loop-cycle", OUT)

# ---------------- pipeline
c = Canvas(2500, 880)
YC = 330
# input: a small pixel grid
rng = np.random.default_rng(7)
img = np.clip(0.55 + 0.25 * rng.standard_normal((8, 8)), 0, 1)
S = 34
x0, y0 = 100, YC - 4 * S
for i in range(8):
    for j in range(8):
        v = img[i, j]
        c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=(v, v, v), ec="white", lw=1.0, zorder=2))
c.text(x0 + 4 * S, y0 - 50, r"$x_i$", fs=32)
arr(c, (x0 + 8 * S + 30, YC), (640, YC), color=BLUE, lw=4.0, head=30)
# the network f(x; theta): a small 3-4-2 diagram in a box
box(c, 960, YC, 560, 420, ec=INK, fc="white", lw=3.4, r=22, z=0)
c.text(960, YC - 268, r"$f(x;\, \theta)$", fs=32)
R = 26
cols = [[YC - 70, YC, YC + 70], [YC - 105, YC - 35, YC + 35, YC + 105], [YC - 40, YC + 40]]
xs = [780, 960, 1140]
for l in range(2):
    for ya in cols[l]:
        for yb in cols[l + 1]:
            c.arrow((xs[l], ya), (xs[l + 1], yb), R, R, color=LAYER[l], lw=1.8, head=11)
for l, ys in enumerate(cols):
    for y in ys:
        c.node((xs[l], y), R, icon="sigmoid" if l else None, icon_color=ACT, lw=2.8)
arr(c, (1260, YC), (1430, YC), color=BLUE, lw=4.0, head=30)
# predicted class probabilities
for k, (lab, p) in enumerate((("dog", 0.39), ("cat", 0.61))):
    y = YC - 45 + k * 90
    c.ax.add_patch(Rectangle((1560, y - 25), 300 * p, 50, fc=tint(BLUE, 0.35 + 0.4 * k), ec="none", zorder=2))
    c.text(1545, y, W(lab), fs=24, ha="right")
    c.text(1560 + 300 * p + 15, y, rf"${p:.2f}$", fs=22, ha="left", color=MUTED)
c.text(1650, YC - 140, r"$\hat{y}_i$", fs=32)
arr(c, (1930, YC), (2060, YC), color=OCHRE, lw=4.0, head=30)
box(c, 2240, YC, 300, 140, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=4.0, r=18)
c.text(2240, YC, r"$\mathcal{L}(\hat{y}_i,\, y_i)$", fs=30)
# backward: from the loss back to the network's weights
c.ax.plot([2240, 2240, 960], [YC + 70, 720, 720], color=TERRA, lw=4.0, zorder=1, solid_joinstyle="round")
arr(c, (960, 720), (960, YC + 215), color=TERRA, lw=4.0, head=30)
c.text(1600, 775, W("backpropagation and gradient descent update the weights"), fs=24, color=TERRA)
c.save("s2-loop-pipeline", OUT)
