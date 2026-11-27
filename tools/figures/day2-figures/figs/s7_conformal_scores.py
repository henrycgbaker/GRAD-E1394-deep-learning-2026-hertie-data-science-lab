"""S7 · Split conformal in pictures. Left: scores s = 1 - p(true label) on n = 500
calibration examples; q-hat is the ceil((n+1)(1-alpha))/n quantile (alpha = 0.1), so about
90 % of scores fall below it. Right: two new inputs. Every label whose score is at most
q-hat joins the prediction set: one label for a confident input, three for an unsure one."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

rng = np.random.default_rng(3)
n, alpha = 500, 0.1
p_true = rng.beta(1.8, 1.0, n)
s = 1 - p_true
level = np.ceil((n + 1) * (1 - alpha)) / n
qhat = np.quantile(s, level, method="higher")
print("qhat", round(qhat, 3), "share below", (s <= qhat).mean())

fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"wspace": 0.3,
                                                                   "width_ratios": [1.25, 1]})
bins = np.linspace(0, 1, 26)
counts, _, patches = a.hist(s, bins=bins, color=tint(INK, 0.25), zorder=2)
for pch, left in zip(patches, bins[:-1]):
    if left + 1e-9 < qhat:
        pch.set_facecolor(tint(BLUE, 0.55))
a.axvline(qhat, color=INK, lw=1.8, ls=(0, (4, 3)), zorder=3)
a.text(qhat + 0.02, counts.max() * 0.75, rf"$\hat{{q}} = {qhat:.2f}$", fontsize=BASE)
a.text(qhat - 0.03, counts.max() * 1.02, r"$90\%$ of scores", color=BLUE,
       fontsize=SMALL + 1, ha="right")
a.set_xlim(0, 1)
a.set_yticks([])
arrow_axes(a, xlabel=r"score $s$ on the calibration set")

classes = ["pro", "neutral", "anti", "off-topic"]
sure = 1 - np.array([0.92, 0.05, 0.02, 0.01])      # p-hat for input 1
unsure = 1 - np.array([0.38, 0.32, 0.27, 0.03])    # p-hat for input 2
w = 0.36
xk = np.arange(len(classes))
for off, sc, name in ((-w / 2, sure, "input 1"), (w / 2, unsure, "input 2")):
    cols = [BLUE if v <= qhat else tint(INK, 0.25) for v in sc]
    b.bar(xk + off, sc, width=w, color=cols, edgecolor=WHITE, lw=1, zorder=2)
    for k, v in enumerate(sc):
        b.text(xk[k] + off, v + 0.02, "1" if off < 0 else "2", ha="center", fontsize=TINY,
               color=GREY)
b.axhline(qhat, color=INK, lw=1.8, ls=(0, (4, 3)), zorder=3)
b.set_xticks(xk)
b.set_xticklabels(classes, fontsize=SMALL + 1)
b.set_ylim(0, 1.08)
b.set_yticks([0, 0.5, 1])
arrow_axes(b, ylabel=r"score $s(x, k)$")
b.tick_params(axis="x", length=0)
b.text(3.55, qhat + 0.03, r"$\hat{q}$", fontsize=BASE, ha="right")
b.set_title("two new inputs, 1 and 2", fontsize=BASE, color=GREY)
save(fig, "s7_conformal_scores")
