"""Data plots for Day 1, blocks 04-05 (group day1b).

Writes into assets/figures/:
  04-batch-size-curves.svg   training loss for batch size 1, 64 and n, from a real run:
                             softmax (multinomial logistic) regression trained by
                             mini-batch SGD on scikit-learn's bundled digits data
                             (1,797 8x8 images, 10 classes; ships with sklearn, no network)

The diagrams for this group (residual-block, 05-feature-hierarchy, 05-maxpool,
05-multichannel-conv, 05-plain-vs-residual, 05-inception-block, vision-tasks) are
hand-authored SVGs in assets/figures/ and are not generated here.

numpy + matplotlib (+ sklearn only to load the bundled dataset); deterministic
(fixed seeds, svg.hashsalt fixed, text kept as text).
Run:  python3 tools/figures/fig_day1b.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402  (bundled file, no download)

OUT = Path(__file__).resolve().parents[2] / "assets" / "figures"

RED, BLUE, TEAL, AMBER = "#a8001c", "#2f4b7c", "#1b7f79", "#b86e00"
INK, INK_SOFT, G100, G200, G400 = "#1f2933", "#52606d", "#f5f7fa", "#e4e7eb", "#9aa5b1"

plt.rcParams.update({
    "svg.hashsalt": "dl-workshop-2026",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "Segoe UI",
                        "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 16,
    "axes.edgecolor": INK_SOFT,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "text.color": INK,
    "axes.titlesize": 16.5,
    "axes.titlecolor": INK,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg", bbox_inches="tight",
                metadata={"Date": None})
    plt.close(fig)


# ------------------------------------------------------------ batch-size curves
def _softmax_sgd(X, y, B, lr, n_steps, record, seed=1):
    """Mini-batch SGD on softmax regression; returns full-training-set loss at `record` steps."""
    n, d = X.shape
    K = int(y.max()) + 1
    Y = np.eye(K)[y]
    W = np.zeros((d, K))
    rng = np.random.default_rng(seed)

    def full_loss(W):
        z = X @ W
        z -= z.max(1, keepdims=True)
        return float(-(z[np.arange(n), y] - np.log(np.exp(z).sum(1))).mean())

    record = set(int(r) for r in record)
    out = {0: full_loss(W)}
    perm, p = rng.permutation(n), 0
    for t in range(1, n_steps + 1):
        if p + B > n:                       # reshuffle every epoch
            perm, p = rng.permutation(n), 0
        idx = perm[p:p + B]
        p += B
        z = X[idx] @ W
        z -= z.max(1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(1, keepdims=True)
        W -= lr * X[idx].T @ (P - Y[idx]) / B
        if t in record:
            out[t] = full_loss(W)
    steps = np.array(sorted(out))
    return steps, np.array([out[s] for s in steps])


def batch_size_curves():
    X, y = load_digits(return_X_y=True)
    X = np.hstack([X / 16.0, np.ones((len(y), 1))])   # scale pixels to [0, 1], add bias column
    n = len(y)
    lr = 0.1                                          # same learning rate for all three runs
    runs = [(1, "batch size 1 (online)", RED),
            (64, "batch size 64 (mini-batch)", TEAL),
            (n, f"batch size n = {n:,} (full batch)", BLUE)]

    max_upd = 300                       # left panel: per update
    max_ep = 20                         # right panel: per epoch (pass over the data)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for B, label, c in runs:
        steps_per_epoch = n / B
        n_steps = int(max(max_upd, max_ep * steps_per_epoch))
        # every step early on (shows the jaggedness), then a log grid for the long tail
        rec = np.unique(np.concatenate([
            np.arange(1, min(n_steps, 2 * n) + 1),
            np.geomspace(1, n_steps, 400).astype(int)]))
        s, L = _softmax_sgd(X, y, B, lr, n_steps, rec)
        m = s <= max_upd
        lw = {1: 1.0, 64: 1.6}.get(B, 4.0)  # full batch drawn wide underneath: 64 nearly coincides
        a.plot(s[m], L[m], color=c, lw=lw, label=label, zorder=3 if B == 64 else 2)
        ep = s / steps_per_epoch
        m = (ep > 0) & (ep <= max_ep)
        b.plot(ep[m], L[m], color=c, lw=1.0 if B == 1 else 1.8)

    a.set_xlabel("update number (steps of gradient descent)")
    a.set_ylabel("training loss (cross-entropy)")
    a.set_title("Per update: bigger batches, cleaner steps", loc="left")
    a.set_xlim(0, max_upd)
    a.set_ylim(0, 2.6)
    a.annotate("64 and n almost coincide", xy=(295, 0.18), ha="right",
               fontsize=15, color=INK_SOFT)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=15.5, bbox_to_anchor=(0.5, 1.0))

    b.set_xscale("log")
    b.set_xlim(5e-4, max_ep)
    b.set_xlabel("epochs (passes over the data, log scale)")
    b.set_title("Per pass over the data: small batches win early", loc="left")
    b.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    b.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    b.annotate("1 update\nper epoch", xy=(2.7, 1.5), fontsize=14.5, color=BLUE)
    fig.tight_layout(w_pad=2.5)
    save(fig, "04-batch-size-curves.svg")


if __name__ == "__main__":
    batch_size_curves()
    print("wrote", OUT / "04-batch-size-curves.svg")
