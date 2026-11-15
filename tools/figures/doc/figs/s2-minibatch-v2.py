"""s2-minibatch-v2: the mini-batch figure set up the other way round (start bottom-left, the bowl tilted
the other way via a steeper theta_1 direction); same message. Based on s2-gd-plots:
 S2 gradient-descent plots (house style, plot_style.arrow_axes):
  s2-minibatch  full-batch vs mini-batch gradient descent on an elongated bowl: the full-batch path (BLUE) is smooth,
                the mini-batch path (TERRA) is noisy but heads to the same minimum (+)
  s2-gd-bowls   gradient descent on a round bowl 1/2(x^2 + y^2), eta = 0.3, and a squashed bowl 1/2(x^2 + 10 y^2),
                eta = 0.18: straight in on the round bowl, zig-zag across the narrow valley on the squashed one"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, BLUE, TERRA, GREY, LW
from s1_common import OUT as _OUT
OUT = sys.argv[1] if len(sys.argv) > 1 else _OUT

GC = "#c9c9c9"     # contour lines


def contours(ax, a, b, xl, yl):
    g1, g2 = np.linspace(*xl, 400), np.linspace(*yl, 400)
    A, B = np.meshgrid(g1, g2)
    ax.contour(A, B, 0.5 * (a * A ** 2 + b * B ** 2), levels=np.geomspace(0.05, 30, 11) if b > 1 else 10,
               colors=GC, linewidths=1.6, zorder=1)
    ax.plot([0], [0], marker="+", ms=18, mew=3, color="#111111", zorder=5)


def gd(p0, a, b, eta, steps, noise=0.0, rng=None):
    p, path = np.array(p0, float), [np.array(p0, float)]
    for _ in range(steps):
        gr = np.array([a * p[0], b * p[1]])
        if noise:
            gr = gr + noise * rng.standard_normal(2)
        p = p - eta * gr
        path.append(p.copy())
    return np.array(path)


# ---------------- full batch vs mini-batch
a, b = 6.0, 1.0
fig, ax = plt.subplots(figsize=(6.4, 8.2))
xl, yl = (-1.9, 1.9), (-3.6, 3.6)
contours(ax, a, b, xl, yl)
rng = np.random.default_rng(11)
mb = gd((-1.5, -3.0), a, b, 0.12, 45, noise=1.6, rng=rng)
fb = gd((-1.5, -3.0), a, b, 0.12, 45)
ax.plot(mb[:, 0], mb[:, 1], "-o", color=TERRA, lw=2.4, ms=5, zorder=3, label=r"$\mathrm{mini\text{-}batch}$")
ax.plot(fb[:, 0], fb[:, 1], "-o", color=BLUE, lw=LW, ms=7, zorder=4, label=r"$\mathrm{full\ batch}$")
ax.plot([-1.5], [-3.0], "o", ms=12, color="#111111", zorder=6)
ax.annotate(r"$\mathrm{start}$", (-1.5, -3.0), xytext=(14, -6), textcoords="offset points", fontsize=20)
arrow_axes(ax, xl, yl, xlabel=r"$\theta_1$", ylabel=r"$\theta_2$")
ax.legend(loc="upper right", frameon=False, fontsize=18, handlelength=2.2)
save(fig, "s2-minibatch-v2", OUT)
