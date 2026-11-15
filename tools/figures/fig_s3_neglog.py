"""Day 1 S3 (The engine II): why the loss is the negative log (three-step build).

Writes into assets/figures/ (stand-ins for the three chart widgets in the SSOT doc):
  d1-s3-neglog-1-log.png   log x; probabilities live in the shaded band (0, 1], where log x <= 0
  d1-s3-neglog-2-flip.png  -log x: mirrored, 0 at x = 1, unbounded as x -> 0
  d1-s3-neglog-3-zoom.png  -log p on (0, 1]: loss for the probability given to the true class
Run:  python3 tools/figures/fig_s3_neglog.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGS = Path(__file__).resolve().parents[2] / "assets" / "figures"
RED, BLUE, BAND, INK = "#a8001c", "#2f4b7c", "#e4e7eb", "#1f2933"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK})


def axes(xlim, ylim):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, facecolor="white")
    plt.close(fig)


x = np.linspace(0.005, 3, 600)

fig, ax = axes((0, 3), (-4, 1.5))
ax.axvspan(0, 1, color=BAND, zorder=0)
ax.text(0.5, 1.15, "probabilities", ha="center", color="#52606d")
ax.plot(x, np.log(x), color=BLUE, lw=2.5, label=r"$\log x$")
ax.plot([1], [0], "o", color=INK)
ax.set_xlabel("x")
ax.legend(frameon=False, loc="lower right")
save(fig, "d1-s3-neglog-1-log.png")

fig, ax = axes((0, 3), (-1.5, 4))
ax.axvspan(0, 1, color=BAND, zorder=0)
ax.plot(x, np.log(x), color=BLUE, lw=1.5, ls="--", alpha=0.5, label=r"$\log x$")
ax.plot(x, -np.log(x), color=RED, lw=2.5, label=r"$-\log x$")
ax.plot([1], [0], "o", color=INK)
ax.set_xlabel("x")
ax.legend(frameon=False, loc="upper right")
save(fig, "d1-s3-neglog-2-flip.png")

p = np.linspace(0.005, 1, 400)
fig, ax = axes((0, 1), (0, 5))
ax.plot(p, -np.log(p), color=RED, lw=2.5)
for pv, label, dx in [(0.9, "confident and right:\nloss 0.1", -0.32), (0.05, "confident and wrong:\nloss 3.0", 0.06)]:
    ax.plot([pv], [-np.log(pv)], "o", color=INK)
    ax.annotate(label, (pv, -np.log(pv)), (pv + dx, -np.log(pv) + 0.9), color=INK, fontsize=11,
                arrowprops={"arrowstyle": "-", "color": "#9aa5b1"})
ax.set_xlabel("p = probability the model gives the true class")
ax.set_ylabel(r"loss $= -\log p$")
save(fig, "d1-s3-neglog-3-zoom.png")
print("wrote d1-s3-neglog-{1,2,3}.png")
