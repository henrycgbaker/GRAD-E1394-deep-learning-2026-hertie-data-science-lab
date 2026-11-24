"""d2-s5-activation-tanh: tanh and its derivative, in the look of Day 1 S2's s1-activation-sigmoid / -relu
(gen_activations_split.py), for the S5 slide that introduces tanh as the RNN's activation."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, BLUE, RED, LW
OUT = os.path.dirname(os.path.abspath(__file__))
z = np.linspace(-6, 6, 600)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
arrow_axes(ax, (-6, 6.3), (-1.25, 1.35), xticks=(-5, 0, 5), yticks=(-1, 0, 1), yticklabels=["-1", "0", "1"],
           xlabel=r"$z$", title=r"$\tanh$")
ax.plot(z, np.tanh(z), color=BLUE, lw=LW, label=r"$\tanh(z)$")
ax.plot(z, 1 - np.tanh(z) ** 2, color=RED, lw=LW, ls=(0, (5, 3)), label=r"$\tanh'(z)$")
ax.legend(frameon=False, fontsize=20, loc="upper left")
save(fig, "d2-s5-activation-tanh", OUT)
