"""S6 Go deeper (attention as kernel regression): a handout version of d2-s5-kernel-regression that reads on its own.
Same data and estimator (50 seeded noisy points from y = 2 sin x + x^0.8; Nadaraya-Watson with a Gaussian kernel of
width parameter w: y_hat(x) = sum_i alpha_i(x) y_i, alpha(x) = softmax over i of -(w (x - x_i))^2 / 2).
  top     the fit: average of all y (equal weights, no attention), fixed kernel w = 1, learned width w ~ 5;
          the weighted averages are plum (attention weights' colour), darker = sharper weighting
  bottom  the weights alpha_i for ONE query, x = 2, over the 50 data points, for w = 1 and w = 5: the same picture
          as one row of attention weights (they sum to 1)
Writes d2-s6-kernel-regression.png (d2-s5-kernel-regression stays as it was)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW, GREY
from d2_common import OUT, PLUM, INK, MUTED, mtick, tint

rng = np.random.default_rng(0)
n = 50
xi = np.sort(rng.uniform(0, 5, n))
f = lambda x: 2 * np.sin(x) + x ** 0.8          # noqa: E731
yi = f(xi) + rng.normal(0, 0.5, n)
xq = np.linspace(0, 5, 300)
LIGHT, DARKP = tint(PLUM, 0.5), PLUM
X0 = 2.0


def weights(x, w):
    k = np.exp(-0.5 * (w * (np.atleast_1d(x)[:, None] - xi[None, :])) ** 2)
    return k / k.sum(1, keepdims=True)


def nw(w):
    return weights(xq, w) @ yi


fig = plt.figure(figsize=(9.2, 7.4))
ax = fig.add_axes([0.1, 0.42, 0.72, 0.5])
ax.scatter(xi, yi, s=26, color=INK, zorder=3, lw=0)
ax.plot(xq, np.full_like(xq, yi.mean()), color=GREY, lw=LW, ls=(0, (5, 3)))
ax.plot(xq, nw(1.0), color=LIGHT, lw=LW + 0.4)
ax.plot(xq, nw(5.0), color=DARKP, lw=LW + 0.4)
ax.axvline(X0, color="#bbbbbb", lw=1.4, ls=(0, (2, 3)), zorder=0)
ax.text(5.1, yi.mean() + 0.05, r"$\mathrm{average\ of\ all}\ y$", fontsize=17, color=GREY, va="center")
ax.text(5.1, nw(1.0)[-1] + 0.25, r"$\mathrm{fixed\ width},\ w = 1$", fontsize=17, color=LIGHT, va="center")
ax.text(5.1, nw(5.0)[-1] - 0.3, r"$\mathrm{learned},\ w \approx 5$", fontsize=17, color=DARKP, va="center")
ax.set_title(r"$\hat{y}(x) = \Sigma_i\, \alpha_i(x)\, y_i$:" + r"$\ \mathrm{a\ weighted\ average\ of\ the\ observed}\ y$",
             fontsize=19, pad=14)
arrow_axes(ax, (0, 5.25), (-1, 5), xticks=range(6), yticks=range(0, 5),
           xticklabels=mtick(range(6)), yticklabels=mtick(range(0, 5)), xlabel=None, ylabel=r"$\hat{y}(x)$")

bx = fig.add_axes([0.1, 0.08, 0.72, 0.22])
for w, col, dx in ((1.0, LIGHT, -0.02), (5.0, DARKP, 0.02)):
    a = weights(X0, w)[0]
    bx.vlines(xi + dx, 0, a, color=col, lw=3)
bx.text(5.1, 0.16, r"$w = 5$" + r"$\mathrm{:\ only\ the\ near\ points}$", fontsize=16, color=DARKP, va="center")
bx.text(5.1, 0.06, r"$w = 1$" + r"$\mathrm{:\ spread\ wide}$", fontsize=16, color=LIGHT, va="center")
bx.text(X0, 0.235, r"$\mathrm{weights}\ \alpha_i\ \mathrm{for\ the\ query}\ x = 2\ \mathrm{(they\ sum\ to\ 1)}$",
        fontsize=17, ha="center", color=INK)
arrow_axes(bx, (0, 5.25), (0, 0.22), xticks=range(6), yticks=(0, 0.2), xticklabels=mtick(range(6)),
           yticklabels=mtick((0, 0.2)), xlabel=r"$x$", ylabel=r"$\alpha_i$")
save(fig, "d2-s6-kernel-regression", OUT)
print("weights at x=2 sum:", weights(X0, 1.0).sum(), weights(X0, 5.0).sum(), "max", weights(X0, 5.0).max().round(3))
