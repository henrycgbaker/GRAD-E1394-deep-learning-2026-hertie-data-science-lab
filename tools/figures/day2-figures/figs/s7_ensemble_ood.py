"""S7 · Why a deep ensemble notices inputs unlike the training data. Five small networks
(one tanh hidden layer, different random seeds) fitted to the same 40 points agree where
there is data and disagree outside it. A single member would extrapolate confidently;
the spread of the five is the warning sign."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

rng = np.random.default_rng(0)
x = rng.uniform(-2, 2, 40)
y = np.sin(1.5 * x) + rng.normal(0, 0.1, x.size)
grid_x = np.linspace(-5, 5, 400)

def member(seed, width=60, lam=1e-3):
    """One hidden layer h = tanh(x w + b) with seed-dependent w, b; output layer by ridge."""
    r = np.random.default_rng(seed)
    w, b = r.normal(0, 1.0, width), r.uniform(-4, 4, width)
    H = lambda v: np.tanh(np.outer(v, w) + b)
    Hx = H(x)
    v = np.linalg.solve(Hx.T @ Hx + lam * np.eye(width), Hx.T @ y)
    return H(grid_x) @ v

preds = np.array([member(s) for s in range(1, 6)])

fig, ax = plt.subplots(figsize=(8.4, 3.8))
ax.axvspan(-2, 2, color=PANEL, zorder=0)
for p in preds:
    ax.plot(grid_x, p, color=BLUE, lw=1.6, alpha=0.9, zorder=2)
ax.plot(x, y, "o", color=INK, ms=4.5, zorder=3)
ax.set_xlim(-5, 5)
ax.set_ylim(-4, 4)
ax.set_xticks([])
ax.set_yticks([])
arrow_axes(ax, xlabel=r"input $x$", ylabel=r"prediction $\hat{y}$")
label(ax, 0, 3.5, "training data", color=GREY, size=SMALL)
label(ax, -3.5, 3.5, "unlike the training data", color=GREY, size=SMALL)
label(ax, 3.5, 3.5, "unlike the training data", color=GREY, size=SMALL)
label(ax, 4.9, -3.7, "5 seeds", color=BLUE, size=SMALL, ha="right")
save(fig, "s7_ensemble_ood")
