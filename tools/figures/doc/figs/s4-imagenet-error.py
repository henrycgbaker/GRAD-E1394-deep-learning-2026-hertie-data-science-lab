"""s4-imagenet-error: ImageNet (ILSVRC) top-5 error of the winning entries, 2011-2015,
with network depth; one human annotator is about 5% (Russakovsky et al. 2015)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, GREY
from s34_common import BLUE, TEAL, MUTED, OUT, tint

D = [(r"hand\ features", "2011", "shallow", 25.8), ("AlexNet", "2012", "8", 15.3), ("ZFNet", "2013", "8", 11.2),
     ("VGG", "2014", "19", 7.3), ("GoogLeNet", "2014", "22", 6.7), ("ResNet", "2015", "152", 3.6)]
fig, ax = plt.subplots(figsize=(13, 5.6))
arrow_axes(ax, (-0.6, 6.0), (0, 30), yticks=(0, 10, 20, 30), yticklabels=["0", "10%", "20%", "30%"],
           ylabel=r"$\mathrm{top\text{-}5\ error}$")
x = np.arange(len(D))
for i, (name, yr, depth, err) in enumerate(D):
    col = GREY if i == 0 else TEAL if i == 5 else BLUE
    ax.bar(i, err, width=0.62, color=tint(col, 0.35), edgecolor=col, lw=2.8, zorder=2)
    ax.text(i, err + 0.7, rf"${err}\%$", ha="center", va="bottom", fontsize=20, zorder=5,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(i, -1.6, rf"$\mathrm{{{name}}}$", ha="center", va="top", fontsize=19)
    ax.text(i, -4.6, rf"$\mathrm{{{yr}}}$", ha="center", va="top", fontsize=17, color=MUTED)
    lab = r"\mathrm{shallow}" if depth == "shallow" else rf"{depth}\ \mathrm{{layers}}"
    ax.text(i, -7.3, f"${lab}$", ha="center", va="top", fontsize=17, color=col)
ax.axhline(5.1, xmin=0, xmax=0.92, color=MUTED, lw=2.4, ls=(0, (5, 3)), zorder=3)
ax.text(5.45, 5.1, r"$\mathrm{human}\approx 5\%$", fontsize=18, color=MUTED, va="center", ha="left")
ax.set_xticks([])
save(fig, "s4-imagenet-error", OUT)
