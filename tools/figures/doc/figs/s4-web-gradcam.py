"""s4-web-gradcam (after Selvaraju et al., Grad-CAM): the recipe as a picture. The last convolutional layer's maps
A_k (here 4 of them, from the hand-set network in s4-web-network-strip), each weighted by alpha_k (the average
gradient of the class score w.r.t. that map), summed, ReLU'd, then stretched over the tile as a heat map.
SCHEMATIC: the alpha_k are invented for illustration; a real Grad-CAM needs a trained network (notebook)."""
from s4_web_common import *

rng = np.random.default_rng(4)
K1 = [np.array([[-1, 0, 1]] * 3), np.array([[-1, 0, 1]] * 3).T,
      np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]]), np.array([[1, 1, 0], [1, 0, -1], [0, -1, -1]])]
X = G - G.mean()
A1 = [np.maximum(corr(X, k), 0) for k in K1]


def pool(A):
    n = A.shape[0] // 2
    return A[:2 * n, :2 * n].reshape(n, 2, n, 2).max(axis=(1, 3))


P1 = [pool(a) for a in A1]
W2 = rng.normal(0, 1, (4, 4, 3, 3))
A2 = [np.maximum(sum(corr(P1[ch], W2[o, ch]) for ch in range(4)), 0) for o in range(4)]
P2 = [pool(a) for a in A2]
P2 = [p / p.max() for p in P2]
alpha = [0.2, 0.9, -0.4, 0.7]
cam = np.maximum(sum(a * p for a, p in zip(alpha, P2)), 0)
cam = cam / cam.max()

c = Canvas(3000, 1000)
S, Y0 = 400, 260
c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(60, 60 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
rect(c, 60, Y0, S, S, fc="none", lw=2.5, z=3)
labels(c, 60 + S / 2, Y0, Y0 + S, "tile", None, None)
harrow(c, (60 + S + 30, Y0 + S / 2), (60 + S + 200, Y0 + S / 2), lw=3.2)
c.text(60 + S + 115, Y0 + S / 2 - 40, T("CNN"), fs=26)
# maps with their weights
MS, MX = 170, 780
for k, (p, a) in enumerate(zip(P2, alpha)):
    y = 120 + k * (MS + 60)
    c.ax.imshow(p, cmap=PMAP, vmin=0, vmax=1, extent=(MX, MX + MS, y + MS, y), zorder=2, interpolation="nearest")
    rect(c, MX, y, MS, MS, fc="none", lw=2, z=3)
    c.text(MX + MS + 120, y + MS / 2, rf"$\times\ {a:+.1f}$", fs=30, color=TEXT)
    c.ax.plot([MX + MS + 235, 1330], [y + MS / 2, 120 + 1.5 * (MS + 60) + MS / 2], color=MUTED, lw=2, zorder=1)
c.text(MX + MS / 2, 70, r"$A_k$", fs=34)
c.text(MX + MS + 120, 70, r"$\alpha_k$", fs=34)
c.ax.add_patch(Circle((1380, 120 + 1.5 * (MS + 60) + MS / 2), 50, fc="white", ec=EDGE, lw=4, zorder=5))
c.text(1380, 120 + 1.5 * (MS + 60) + MS / 2, r"$\Sigma$", fs=40, z=8)
cy = 120 + 1.5 * (MS + 60) + MS / 2
harrow(c, (1435, cy), (1560, cy), lw=3.2)
c.text(1500, cy - 40, T("ReLU"), fs=24)
c.ax.imshow(cam, cmap=PMAP, vmin=0, vmax=1, extent=(1600, 1600 + S, cy + S / 2, cy - S / 2), zorder=2,
            interpolation="nearest")
rect(c, 1600, cy - S / 2, S, S, fc="none", lw=2.5, z=3)
labels(c, 1600 + S / 2, cy - S / 2, cy + S / 2, "class map", r"$\mathrm{ReLU}(\Sigma_k\, \alpha_k A_k)$", r"$14 \times 14$")
harrow(c, (1600 + S + 30, cy), (1600 + S + 170, cy), lw=3.2)
c.text(1600 + S + 100, cy - 40, T("stretch"), fs=24)
OX = 1600 + S + 200
c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(OX, OX + S, cy + S / 2, cy - S / 2), zorder=2,
            interpolation="nearest")
up = np.kron(cam, np.ones((4, 4)))[:64, :64]
from matplotlib.colors import to_rgba
rgba = np.zeros((up.shape[0], up.shape[1], 4))
rgba[..., :3] = to_rgba('#6d4f7c')[:3]
rgba[..., 3] = 0.9 * up ** 0.8
c.ax.imshow(rgba, extent=(OX, OX + S * up.shape[1] / 64, cy - S / 2 + S * up.shape[0] / 64, cy - S / 2),
            zorder=3, interpolation="bilinear")
rect(c, OX, cy - S / 2, S, S, fc="none", lw=2.5, z=4)
labels(c, OX + S / 2, cy - S / 2, cy + S / 2, "where the evidence is", None, None)
c.save("s4-web-gradcam", OUT)
