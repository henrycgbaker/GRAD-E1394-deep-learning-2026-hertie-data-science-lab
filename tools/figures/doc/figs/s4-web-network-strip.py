"""s4-web-network-strip (after CNN Explainer's overview): one real tile passing through a small CNN, every layer's
feature maps shown as a column. Layer-1 kernels are hand-set edge detectors (vertical, horizontal, two diagonals);
layer-2 kernels combine them (fixed random seed). Not a trained network: it shows the mechanics, not learned features.
Maps: plum, each scaled to its own maximum."""
from s4_web_common import *

rng = np.random.default_rng(4)
K1 = [np.array([[-1, 0, 1]] * 3), np.array([[-1, 0, 1]] * 3).T,
      np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]]), np.array([[1, 1, 0], [1, 0, -1], [0, -1, -1]])]
X = G - G.mean()
A1 = [np.maximum(corr(X, k), 0) for k in K1]                       # 4 x 62 x 62


def pool(A):
    n = A.shape[0] // 2
    return A[:2 * n, :2 * n].reshape(n, 2, n, 2).max(axis=(1, 3))


P1 = [pool(a) for a in A1]                                        # 4 x 31 x 31
W2 = rng.normal(0, 1, (4, 4, 3, 3))
A2 = [np.maximum(sum(corr(P1[c], W2[o, c]) for c in range(4)), 0) for o in range(4)]   # 4 x 29 x 29
P2 = [pool(a) for a in A2]                                        # 4 x 14 x 14

c = Canvas(3000, 1120)
S, GAPY, Y0 = 190, 26, 180
cols = [("input", [G], "gray", r"$64 \times 64$"),
        ("conv 3×3 + ReLU", A1, PMAP, r"$4 \times 62 \times 62$"),
        ("max pool", P1, PMAP, r"$4 \times 31 \times 31$"),
        ("conv 3×3 + ReLU", A2, PMAP, r"$4 \times 29 \times 29$"),
        ("max pool", P2, PMAP, r"$4 \times 14 \times 14$")]
x = 80
H = 4 * S + 3 * GAPY
centres = []
for k, (title, maps, cmap, dims) in enumerate(cols):
    if k == 0:
        s = 2 * S
        y = Y0 + (H - s) / 2
        c.ax.imshow(maps[0], cmap="gray", vmin=0, vmax=1, extent=(x, x + s, y + s, y), zorder=2,
                    interpolation="nearest")
        rect(c, x, y, s, s, fc="none", lw=2.5, z=3)
        w = s
    else:
        s = S
        for j, m in enumerate(maps):
            y = Y0 + j * (S + GAPY)
            c.ax.imshow(m, cmap=cmap, vmin=0, vmax=float(np.percentile(m, 98)) or 1, extent=(x, x + s, y + s, y), zorder=2,
                        interpolation="nearest")
            rect(c, x, y, s, s, fc="none", lw=2, z=3)
        w = s
    c.text(x + w / 2, Y0 - 60, T(title), fs=27)
    c.text(x + w / 2, Y0 + H + 50, dims, fs=23, color=MUTED)
    centres.append((x, x + w))
    x += w + 250
for (a, b), (cnext, _) in zip(centres[:-1], centres[1:]):
    harrow(c, (b + 30, Y0 + H / 2), (cnext - 30, Y0 + H / 2), lw=3.2)
# end: flatten to the dense head
harrow(c, (centres[-1][1] + 30, Y0 + H / 2), (centres[-1][1] + 200, Y0 + H / 2), lw=3.2)
c.text(centres[-1][1] + 330, Y0 + H / 2, T("dense"), fs=27)
c.text(centres[-1][1] + 330, Y0 + H / 2 + 45, T("class scores"), fs=22, color=MUTED)
c.save("s4-web-network-strip", OUT)
