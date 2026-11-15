"""S5: attention as kernel regression. 50 noisy points from y = 2 sin x + x^0.8 (as in the text);
average pooling (grey), Nadaraya-Watson with Gaussian kernel at w = 1 (blue) and the learned w ~ 5 (teal).
Data are re-simulated (seeded), so individual points differ from the original figure."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW, GREY
from d2_common import OUT, BLUE, TEAL, INK, mtick

rng = np.random.default_rng(0)
n = 50
xi = np.sort(rng.uniform(0, 5, n))
f = lambda x: 2 * np.sin(x) + x ** 0.8
yi = f(xi) + rng.normal(0, 0.5, n)
xq = np.linspace(0, 5, 300)


def nw(w):
    K = np.exp(-0.5 * (w * (xq[:, None] - xi[None, :])) ** 2)   # one row of attention weights per query
    A = K / K.sum(1, keepdims=True)
    return A @ yi


fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.scatter(xi, yi, s=26, color=INK, zorder=3, lw=0)
ax.plot(xq, np.full_like(xq, yi.mean()), color=GREY, lw=LW, ls=(0, (5, 3)))
ax.plot(xq, nw(1.0), color=BLUE, lw=LW)
ax.plot(xq, nw(5.0), color=TEAL, lw=LW)
ax.text(5.08, yi.mean(), r"$\mathrm{mean}$", fontsize=20, color=GREY, va="center")
ax.text(5.08, nw(1.0)[-1] + 0.12, r"$w = 1$", fontsize=20, color=BLUE, va="center")
ax.text(5.08, nw(5.0)[-1] - 0.22, r"$w \approx 5$", fontsize=20, color=TEAL, va="center")
arrow_axes(ax, (0, 5.25), (-1, 5), xticks=range(6), yticks=range(0, 5),
           xticklabels=mtick(range(6)), yticklabels=mtick(range(0, 5)),
           xlabel=r"$x$", ylabel=r"$\hat{y}(x)$")
save(fig, "d2-s5-kernel-regression", OUT)
