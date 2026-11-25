"""S5 · Why divide by sqrt(d_k). Random queries and keys with unit-variance entries, m = 16
keys per query (2,000 queries per point). Without scaling (RED) the scores' spread grows
like sqrt(d_k), so the softmax piles almost all weight on one key as d_k grows (near
one-hot, vanishing gradients). Divided by sqrt(d_k) (TEAL, attention) the spread stays at
1 and the largest weight stays moderate whatever d_k. Grey dashed line: uniform 1/16."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

rng = np.random.default_rng(0)
m, nq = 16, 2000
dks = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])


def mean_max_weight(dk, scale):
    q = rng.standard_normal((nq, dk))
    k = rng.standard_normal((nq, m, dk))
    s = np.einsum("nd,nmd->nm", q, k)
    if scale:
        s = s / np.sqrt(dk)
    s = s - s.max(1, keepdims=True)
    a = np.exp(s)
    a /= a.sum(1, keepdims=True)
    return a.max(1).mean()


raw = [mean_max_weight(d, False) for d in dks]
scaled = [mean_max_weight(d, True) for d in dks]

fig, ax = plt.subplots(figsize=(6.6, 3.8))
ax.semilogx(dks, raw, "o-", color=RED, ms=5, base=2)
ax.semilogx(dks, scaled, "o-", color=TEAL, ms=5, base=2)
ax.axhline(1 / m, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=0)
ax.text(560, raw[-1], r"$\mathbf{q}\mathbf{k}^{\top}$", color=RED, va="center",
        fontsize=BASE)
ax.text(560, scaled[-1], r"$\mathbf{q}\mathbf{k}^{\top} / \sqrt{d_k}$", color=TEAL,
        va="center", fontsize=BASE)
ax.text(560, 1 / m + 0.045, r"uniform, $1/16$", color=GREY, va="center", fontsize=SMALL)
ax.axvline(64, color=RULE, lw=1.0, zorder=0)
ax.text(64, 1.03, r"$d_k = 64$", color=GREY, ha="center", fontsize=SMALL)
ax.set_xticks(dks)
ax.set_xticklabels([str(d) for d in dks])
ax.minorticks_off()
ax.set_ylim(0, 1.0)
ax.set_xlim(0.8, 600)
arrow_axes(ax, xlabel=r"key dimension $d_k$ (log scale)", ylabel="largest weight (mean)")
print("raw:", np.round(raw, 2), "scaled:", np.round(scaled, 2))
save(fig, "s5_sqrt_dk")
