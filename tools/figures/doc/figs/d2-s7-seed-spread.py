"""S7: is +1.2 points real? Macro-F1 on test for 5 seeds of each model, with means.
Data read off the original figure (values approximate to ~0.001)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW
from d2_common import OUT, BLUE, TEAL, mtick

xgb = np.array([0.815, 0.807, 0.806, 0.804, 0.8035])     # data read off the original
enc = np.array([0.8355, 0.8275, 0.825, 0.8055, 0.8025])  # data read off the original
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for x, v, c in ((0, xgb, BLUE), (1, enc, TEAL)):
    jit = np.array([-0.06, 0.03, -0.02, 0.06, -0.04])
    ax.scatter(x + jit, v, s=110, color=c, zorder=3, lw=0)
    ax.plot([x - 0.28, x + 0.28], [v.mean()] * 2, color=c, lw=LW, zorder=2)
    ax.text(x + 0.32, v.mean(), f"${v.mean():.3f}$", fontsize=18, color=c, va="center")
arrow_axes(ax, (-0.5, 1.6), (0.79, 0.845), xticks=[0, 1], yticks=[0.80, 0.82, 0.84],
           xticklabels=[r"$\mathrm{XGBoost}$", r"$\mathrm{fine\text{-}tuned\ encoder}$"],
           yticklabels=mtick([0.80, 0.82, 0.84], "{:.2f}"), ylabel=r"$\mathrm{macro\text{-}F}_1$")
ax.tick_params(axis="x", length=0)
save(fig, "d2-s7-seed-spread", OUT)
