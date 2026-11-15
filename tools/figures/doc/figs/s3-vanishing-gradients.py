"""s3-vanishing-gradients: a simulated 20-layer network (width 256, row-vector convention).
Forward a batch of random inputs, backpropagate a unit gradient from the output, and record
||dL/dz^(l)|| per layer. Sigmoid + Xavier init vs ReLU + He init."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, LW
from s34_common import PLUM, TEAL, OUT

L, D, N = 20, 256, 64


def grad_norms(act, seed=0):
    rng = np.random.default_rng(seed)
    std = np.sqrt(1 / D) if act == "sigmoid" else np.sqrt(2 / D)     # Xavier vs He
    Ws = [rng.normal(0, std, (D, D)) for _ in range(L)]
    h = rng.normal(0, 1, (N, D))                 # x: N rows of 1 x d
    zs = []
    for W in Ws:                                 # z = hW + b (b = 0), h = g(z)
        z = h @ W
        zs.append(z)
        h = 1 / (1 + np.exp(-z)) if act == "sigmoid" else np.maximum(z, 0)
    dh = rng.normal(0, 1, (N, D))                # upstream gradient at the output
    norms = []
    for W, z in zip(Ws[::-1], zs[::-1]):
        if act == "sigmoid":
            s = 1 / (1 + np.exp(-z))
            dz = dh * s * (1 - s)
        else:
            dz = dh * (z > 0)
        norms.append(np.linalg.norm(dz) / np.sqrt(N))
        dh = dz @ W.T
    return np.array(norms)                       # index 0 = last layer (1 back from the output)


ks = np.arange(1, L + 1)
fig, ax = plt.subplots(figsize=(9.5, 5.6))
arrow_axes(ax, (0, 21), (1e-12, 1e2), xticks=(1, 5, 10, 15, 20),
           yticks=(1e-12, 1e-9, 1e-6, 1e-3, 1),
           yticklabels=[r"$10^{-12}$", r"$10^{-9}$", r"$10^{-6}$", r"$10^{-3}$", "1"],
           xlabel=r"$\mathrm{layers\ back\ from\ the\ output}$",
           ylabel=r"$\Vert\partial\mathcal{L}/\partial z^{(\ell)}\Vert$", log_y=True)
ax.minorticks_off()
for act, col, lab in [("sigmoid", PLUM, r"$\mathrm{sigmoid{,}\ Xavier\ init}$"),
                      ("relu", TEAL, r"$\mathrm{ReLU{,}\ He\ init}$")]:
    g = grad_norms(act)
    ax.plot(ks, g, color=col, lw=LW, marker="o", ms=7, label=lab)
ax.legend(frameon=False, fontsize=19, loc="lower left")
save(fig, "s3-vanishing-gradients", OUT)
