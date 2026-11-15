"""s4-web-kernel-gallery (after Setosa's 'Image Kernels Explained Visually'): five classic 3x3 kernels, each written
out above what it does to the tile. Results shown in grey, clipped to 0..1 as an image viewer would.
Kernel cells: blue, one hue, deeper = larger (per kernel)."""
from s4_web_common import *

KS = [("identity", np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])),
      ("blur", np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16),
      ("sharpen", np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])),
      ("outline", np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])),
      ("emboss", np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]))]
FRAC = {1 / 16: r"\frac{1}{16}", 2 / 16: r"\frac{2}{16}", 4 / 16: r"\frac{4}{16}"}


def f(v):
    if abs(v - round(v)) > 1e-9:
        return "$" + FRAC[min(FRAC, key=lambda k: abs(k - v))] + "$"
    return f"${int(round(v))}$"


c = Canvas(2900, 1080)
CELL, S, PW = 96, 400, 560
for k, (name, K) in enumerate(KS):
    x0 = 70 + k * PW
    kx = x0 + (S - 3 * CELL) / 2
    ky = 150
    grid(c, kx, ky, K, CELL, fcs=kcol(K), fmt=f, fs=26)
    c.text(x0 + S / 2, ky - 50, T(name), fs=30)
    Y = np.clip(corr(G, K), 0, 1)
    iy = ky + 3 * CELL + 120
    harrow(c, (x0 + S / 2, ky + 3 * CELL + 20), (x0 + S / 2, iy - 20), lw=3.2)
    c.ax.imshow(Y, cmap="gray", vmin=0, vmax=1, extent=(x0, x0 + S, iy + S, iy), zorder=2, interpolation="nearest")
    rect(c, x0, iy, S, S, fc="none", lw=2.5, z=3)
    c.text(x0 + S / 2, iy + S + 50, r"$X \star W$", fs=28)
c.save("s4-web-kernel-gallery", OUT)
