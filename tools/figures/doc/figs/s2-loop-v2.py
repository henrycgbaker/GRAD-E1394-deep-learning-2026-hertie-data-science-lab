"""s2-loop-pipeline-v2: one example through the loop, coloured to match s2-loop-cycle.
  forward BLUE (input pixels, arrows, the network box and f(x; theta), the prediction), loss OCHRE,
  backpropagation TERRA (down from the loss and left into a module holding grad_theta L),
  gradient descent TEAL (from that module, with the update rule, back up into the network).
s2-loop-epochs: batches, epochs and early stopping. Top: the training set cut into mini-batches; one step per batch,
one epoch = every batch once, repeated. Bottom, on the same epoch axis: training and validation loss, with a dotted
line at the validation minimum (early stopping: keep those weights).
Run: python s2-loop-v2.py [outdir]"""
import sys
import numpy as np
from matplotlib.patches import Rectangle
from s1_common import Canvas, OUT as _OUT, W, box, arr, tint, BLUE, TEAL, OCHRE, TERRA, MUTED, INK, ACT, LAYER

OUT = sys.argv[1] if len(sys.argv) > 1 else _OUT

# ---------------- pipeline v2
c = Canvas(2500, 980)
YC = 330
rng = np.random.default_rng(7)
img = np.clip(0.55 + 0.25 * rng.standard_normal((8, 8)), 0, 1)
S = 34
x0, y0 = 100, YC - 4 * S
for i in range(8):
    for j in range(8):
        c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=tint(BLUE, 0.15 + 0.85 * (1 - img[i, j])),
                                 ec="white", lw=1.0, zorder=2))
c.text(x0 + 4 * S, y0 - 50, r"$x_i$", fs=32, color=BLUE)
arr(c, (x0 + 8 * S + 30, YC), (640, YC), color=BLUE, lw=4.0, head=30)
box(c, 960, YC, 560, 420, ec=BLUE, fc="white", lw=3.6, r=22, z=0)
c.text(960, YC - 268, r"$f(x;\, \theta)$", fs=32, color=BLUE)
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
for k, (lab, p) in enumerate((("dog", 0.39), ("cat", 0.61))):
    y = YC - 45 + k * 90
    c.ax.add_patch(Rectangle((1560, y - 25), 300 * p, 50, fc=tint(BLUE, 0.35 + 0.4 * k), ec="none", zorder=2))
    c.text(1545, y, W(lab), fs=24, ha="right")
    c.text(1560 + 300 * p + 15, y, rf"${p:.2f}$", fs=22, ha="left", color=MUTED)
c.text(1650, YC - 140, r"$\hat{y}_i$", fs=32, color=BLUE)
arr(c, (1930, YC), (2060, YC), color=OCHRE, lw=4.0, head=30)
box(c, 2240, YC, 300, 140, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=4.0, r=18)
c.text(2240, YC, r"$\mathcal{L}(\hat{y}_i,\, y_i)$", fs=30)
# backpropagation: down from the loss, then left into the gradient module
YB = 760
XM = 1700
c.ax.plot([2240, 2240, XM + 190], [YC + 70, YB, YB], color=TERRA, lw=4.0, zorder=1, solid_joinstyle="round")
arr(c, (XM + 260, YB), (XM + 175, YB), color=TERRA, lw=4.0, head=30)
c.text(2240 - 30, (YC + 70 + YB) / 2 + 40, W("backpropagation"), fs=26, color=TERRA, ha="right")
box(c, XM, YB, 340, 140, ec=TERRA, fc=tint(TERRA, 0.12), lw=4.0, r=18)
c.text(XM, YB, r"$\nabla_\theta \mathcal{L}$", fs=34, color=TERRA)
# gradient descent: left from the module, then up into the network
c.ax.plot([XM - 175, 960, 960], [YB, YB, YC + 300], color=TEAL, lw=4.0, zorder=1, solid_joinstyle="round")
arr(c, (960, YC + 320), (960, YC + 215), color=TEAL, lw=4.0, head=30)
c.text((XM - 175 + 960) / 2 + 40, YB - 52, W("gradient descent"), fs=26, color=TEAL)
c.text((XM - 175 + 960) / 2 + 40, YB + 58, r"$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}$", fs=28, color=TEAL)
c.save("s2-loop-pipeline-v2", OUT)

# ---------------- batches -> epochs -> early stopping
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["cmr10"]
matplotlib.rcParams["axes.formatter.use_mathtext"] = True
from plot_style import arrow_axes, LW

E, NB = 12, 5                                   # epochs drawn, batches per epoch
fig = plt.figure(figsize=(16, 9), dpi=200)
top = fig.add_axes([0.08, 0.66, 0.86, 0.27]); bot = fig.add_axes([0.08, 0.10, 0.86, 0.46])
top.set_xlim(0, E); top.set_ylim(0, 3.2); top.axis("off")
pal = [tint(BLUE, t) for t in (0.25, 0.4, 0.55, 0.7, 0.85)]
bw = 1 / NB
for e in range(E):
    for b in range(NB):
        top.add_patch(Rectangle((e + b * bw + 0.01, 1.0), bw - 0.02, 0.8, fc=pal[b], ec="white", lw=1.2))
    top.plot([e, e], [0.75, 2.05], color="#bbbbbb", lw=1.2)
top.plot([E, E], [0.75, 2.05], color="#bbbbbb", lw=1.2)
# annotate epoch 1
top.annotate("", xy=(0, 2.25), xytext=(1, 2.25), arrowprops=dict(arrowstyle="<->", lw=2, color=INK))
top.text(0.5, 2.55, "1 epoch = every batch once", ha="center", fontsize=17, color=INK)
top.annotate("", xy=(1 + 0.5 * bw, 1.0), xytext=(1.9, 0.25), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=MUTED))
top.text(1.95, 0.25, "1 mini-batch = 1 step (forward, loss, backward, update)", fontsize=16, color=MUTED, va="center")
top.text(E / 2 + 2, 2.55, "then the same data again, reshuffled: epoch 2, 3, ...", ha="center", fontsize=16, color=MUTED)
# losses
ep = np.linspace(0.2, E, 300)
train = 0.15 + 1.9 * np.exp(-ep / 2.6)
val = 0.42 + 1.6 * np.exp(-ep / 2.4) + 0.028 * (ep - 5.5) ** 2 * (ep > 5.5)
best = ep[np.argmin(val)]
arrow_axes(bot, (0, E), (0, 2.2), xticks=range(0, E + 1, 2), xlabel=r"$\mathrm{epoch}$",
           ylabel=r"$\mathcal{L}$")
bot.plot(ep, train, color=BLUE, lw=LW, label="training loss")
bot.plot(ep, val, color=OCHRE, lw=LW, label="validation loss")
bot.axvline(best, color=INK, lw=2, ls=(0, (4, 4)))
bot.text(best + 0.15, 1.9, "early stopping:\nkeep the weights from here", fontsize=16, color=INK, va="top")
bot.text(E - 0.2, val[-1] + 0.08, "validation loss", color=OCHRE, fontsize=17, ha="right")
bot.text(E - 0.2, train[-1] + 0.08, "training loss", color=BLUE, fontsize=17, ha="right")
bot.text(9.6, 0.58, "still falling on training data,\nrising on unseen data: overfitting", fontsize=14, color=MUTED, ha="center", va="center")
for ext in ("png", "svg"):
    fig.savefig(f"{OUT}/s2-loop-epochs.{ext}", facecolor="white")
print("wrote", OUT, round(best, 2))
