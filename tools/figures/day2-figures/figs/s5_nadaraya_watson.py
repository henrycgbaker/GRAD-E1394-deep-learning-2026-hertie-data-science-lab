"""S5 · From average pooling to a learnable bandwidth. 50 noisy points from
y = 2 sin x + x^0.8 (noise sd 0.5, seed 0). Three weighted averages of the observed y_i:
the plain mean (GREY, dashed: no query at all), Nadaraya-Watson with w = 1 (BLUE: weights
depend on the query, nothing learned) and with the bandwidth w fitted by leave-one-out
(TEAL, attention colour: w ~ 5). alpha_i(x) = softmax_i(-((x - x_i) w)^2 / 2).
The script prints the leave-one-out errors quoted in the text (about 0.32, 0.68, 1.3)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 5, 50))
y = 2 * np.sin(x) + x ** 0.8 + rng.normal(0, 0.5, 50)


def weights(q, keys, w, loo=False):
    s = -0.5 * ((q[:, None] - keys[None, :]) * w) ** 2
    if loo:
        np.fill_diagonal(s, -np.inf)       # leave each point out of its own average
    s = s - s.max(1, keepdims=True)
    a = np.exp(s)
    return a / a.sum(1, keepdims=True)


def loo_err(w):
    return np.mean((weights(x, x, w, loo=True) @ y - y) ** 2)


ws = np.linspace(0.5, 15, 581)
w_best = ws[np.argmin([loo_err(w) for w in ws])]
print(f"w* = {w_best:.2f}, LOO error {loo_err(w_best):.2f}; w = 1: {loo_err(1):.2f}; "
      f"mean: {np.mean((y - y.mean()) ** 2) * 50 / 49:.2f}")

q = np.linspace(0, 5, 400)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(x, y, s=14, color=INK, zorder=4, lw=0)
ax.axhline(y.mean(), color=GREY, lw=2.2, ls=(0, (5, 3)), zorder=2)
ax.plot(q, weights(q, x, 1.0) @ y, color=BLUE, zorder=3)
ax.plot(q, weights(q, x, w_best) @ y, color=TEAL, zorder=3)
ax.text(5.1, y.mean(), "mean", color=GREY, va="center", fontsize=BASE)
ax.text(5.1, (weights(q[-1:], x, 1.0) @ y)[0], r"$w = 1$", color=BLUE, va="center",
        fontsize=BASE)
ax.text(5.1, (weights(q[-1:], x, w_best) @ y)[0] - 0.15, r"$w \approx 5$", color=TEAL,
        va="center", fontsize=BASE)
ax.set_xlim(0, 5.05)
ax.set_ylim(-1, 5)
ax.set_xticks(range(6))
ax.set_yticks(range(0, 5))
arrow_axes(ax, xlabel=r"$x$", ylabel=r"$\hat{y}(x)$")
save(fig, "s5_nadaraya_watson")
