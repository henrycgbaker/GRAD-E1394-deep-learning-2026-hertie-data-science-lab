"""S6 · Cost per block as context length n grows (d = 768): attention ~ n^2 d,
projections + MLP ~ n d^2; they cross at n = d. Left: linear axes; right: log-log."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

d = 768
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.32})

# left: linear, n from 0 to 4d
n = np.linspace(0, 4 * d, 400)
r = n / d
a.plot(n, r ** 2, color=RED, label=r"attention: $n^2 d$")
a.plot(n, r, color=BLUE, label=r"projections + MLP: $n d^2$")
a.plot([d], [1], "o", color=INK, ms=7, zorder=5)
a.annotate(r"$n = d$", (d, 1), xytext=(d - 260, 3.0), fontsize=SMALL + 1,
           arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
a.set_xlim(0, 4 * d)
a.set_ylim(0, 16)
a.set_xticks([0, d, 2 * d, 3 * d, 4 * d])
a.set_xticklabels(["0", "768", "1,536", "2,304", "3,072"])
a.set_yticks([0, 4, 8, 12, 16])
arrow_axes(a, xlabel=r"context length $n$", ylabel=r"cost per block (units of $d^3$)")
a.set_title(r"short contexts ($d = 768$)", fontsize=BASE, color=GREY)

# right: log-log up to 128k
n = np.logspace(np.log10(512), np.log10(131072), 400)
r = n / d
b.loglog(n, r ** 2, color=RED)
b.loglog(n, r, color=BLUE)
b.plot([d], [1], "o", color=INK, ms=7, zorder=5)
b.annotate(r"$n = d$", (d, 1), xytext=(d * 1.6, 0.25), fontsize=SMALL + 1,
           arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
b.set_xlim(512, 131072)
b.set_ylim(0.1, 1e5)
b.set_xticks([512, 2048, 8192, 32768, 131072])
b.set_xticklabels(["512", "2k", "8k", "32k", "128k"])
b.minorticks_off()
arrow_axes(b, xlabel=r"context length $n$ (log scale)")
b.set_title(r"long contexts, log scale on both axes", fontsize=BASE, color=GREY)

fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08),
           fontsize=BASE)
save(fig, "s6_cost_scaling")
