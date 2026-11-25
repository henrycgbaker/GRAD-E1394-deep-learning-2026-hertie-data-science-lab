"""S7 · Is +1.2 points real? Macro-F1 on test for XGBoost and a fine-tuned encoder, five
seeds each (dots), with each model's mean (line). The encoder's mean is 1.2 points higher,
but its seeds spread about three times as widely."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

xgb = np.array([0.8150, 0.8070, 0.8060, 0.8040, 0.8035])
enc = np.array([0.8357, 0.8275, 0.8250, 0.8055, 0.8025])
jit = np.array([-0.06, 0.04, -0.03, 0.08, -0.08])

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for x, vals, c in ((0, xgb, BLUE), (1, enc, TEAL)):
    ax.plot(x + jit, vals, "o", color=c, ms=10, zorder=3)
    m = vals.mean()
    ax.plot([x - 0.28, x + 0.28], [m, m], color=c, lw=3.2, solid_capstyle="butt", zorder=2)
    ax.text(x + 0.33, m, f"{m:.3f}", color=c, va="center", fontsize=BASE)
    print(f"mean {m:.4f}  sd {vals.std(ddof=1):.4f}")

ax.set_xlim(-0.55, 1.75)
ax.set_ylim(0.79, 0.845)
ax.set_xticks([0, 1])
ax.set_xticklabels(["XGBoost", "fine-tuned encoder"])
ax.set_yticks([0.80, 0.82, 0.84])
ax.set_yticklabels(["0.80", "0.82", "0.84"])
ax.tick_params(axis="x", length=0, pad=8)
arrow_axes(ax, ylabel=r"macro-F$_1$ on test")
label(ax, 1.75, 0.79 + 0.003, "5 seeds each", color=GREY, size=SMALL, ha="right",
      va="bottom")

save(fig, "s7_seeds")
