"""s3-batch-size: a real run. Softmax regression on scikit-learn's digits (n = 1797),
learning rate 0.1, batch size 1, 64 and n. Left: loss per update. Right: loss per epoch (log x)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from plot_style import arrow_axes, save, LW
from s34_common import BLUE, TEAL, TERRA, OUT

X, y = load_digits(return_X_y=True)
X = X / 16.0                              # pixels to [0, 1]; X is n x d, rows are examples
n, d = X.shape
K = 10
Y = np.eye(K)[y]
ETA = 0.1


def full_loss(W, b):
    Z = X @ W + b
    Z -= Z.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(Z).sum(1)) - (Z * Y).sum(1)))


def run(B, steps, seed=0):
    rng = np.random.default_rng(seed)
    W, b = np.zeros((d, K)), np.zeros(K)
    order, pos = rng.permutation(n), 0
    hist = [full_loss(W, b)]
    for _ in range(steps):
        if pos + B > n:
            order, pos = rng.permutation(n), 0
        idx = order[pos:pos + B]
        pos += B
        Z = X[idx] @ W + b
        P = np.exp(Z - Z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = (P - Y[idx]) / len(idx)          # dL/dZ for the batch
        W -= ETA * X[idx].T @ G
        b -= ETA * G.sum(0)
        hist.append(full_loss(W, b))
    return np.array(hist)


runs = [(1, r"$B = 1$", TERRA, 1.6), (64, r"$B = 64$", TEAL, LW), (n, r"$B = n$", BLUE, LW * 1.9)]
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2))
fig.subplots_adjust(wspace=0.22)
STEPS = 300
for ax in axs:
    pass
arrow_axes(axs[0], (0, 310), (0, 2.9), xticks=(0, 100, 200, 300), yticks=(0, 0.5, 1, 1.5, 2, 2.5),
           xlabel=r"$\mathrm{update}$", ylabel=r"$\mathcal{L}_{\mathrm{train}}$")
axs[1].set_xscale("log")
arrow_axes(axs[1], (5e-4, 40), (0, 2.9), xticks=(1e-3, 1e-2, 1e-1, 1, 10),
           xticklabels=[r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1", "10"], yticks=(0, 0.5, 1, 1.5, 2, 2.5),
           xlabel=r"$\mathrm{epoch\ (log\ scale)}$")
axs[1].minorticks_off()
for B, lab, col, lw in runs[::-1]:
    h_upd = run(B, STEPS)
    axs[0].plot(np.arange(STEPS + 1), h_upd, color=col, lw=lw, label=lab, solid_capstyle="round")
    ep_steps = int(30 * n / B)                     # 30 epochs worth of updates
    h = run(B, ep_steps) if ep_steps != STEPS else h_upd
    e = np.arange(1, len(h)) * B / n
    keep = np.unique(np.round(np.geomspace(1, len(e), 2500)).astype(int) - 1)   # even on a log axis
    axs[1].plot(e[keep], h[1:][keep], color=col, lw=lw, solid_capstyle="round")
hs, ls = axs[0].get_legend_handles_labels()
axs[0].legend(hs[::-1], ls[::-1], frameon=False, fontsize=21, loc="upper right")
save(fig, "s3-batch-size", OUT)
