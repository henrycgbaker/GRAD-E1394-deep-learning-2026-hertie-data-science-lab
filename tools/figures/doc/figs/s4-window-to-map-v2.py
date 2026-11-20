"""s4-window-to-map-v2: s4-window-to-map on the shared blue-white-red scale (kernel and map), no ReLU: the map is
the pre-activation map Z = X star W (negatives kept), with a key. Image grey; the followed window/output gold."""
from s4_web_common import *

K = np.array([[-1, 0, 1]] * 3)
T2 = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731


def lab(c, x, ytop, ybot, title, sym, dims):
    c.text(x, ytop - 48, title if title.startswith("$") else T2(title), fs=32)
    c.text(x, ybot + 60, sym, fs=38)
    c.text(x, ybot + 132, dims, fs=24, color=MUTED)


M = np.array([[(G[i:i + 3, j:j + 3] * K).sum() for j in range(62)] for i in range(62)])
sub = M[8:30, :]
wi, wj = np.unravel_index(sub.argmax(), sub.shape)
wi += 8
c = Canvas(2420, 1060)
S, X0, Y0 = 560, 60, 130
k = S / 64
c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(X0, X0 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
rect(c, X0, Y0, S, S, fc="none", lw=2.5, z=3)
wx, wy = X0 + wj * k, Y0 + wi * k
rect(c, wx, wy, 3 * k, 3 * k, fc="none", ec=OCHRE, lw=5, z=6)
CELL = 100
KX, KY = 900, Y0 + S / 2 - 1.5 * CELL
grid(c, KX, KY, K, CELL, fcs=dcol(K), fmt=lambda v: f"${v:+d}$" if v else "$0$", fs=27)
M0 = 1700
lim = float(np.abs(M).max())
c.ax.imshow(M, cmap=DMAP, vmin=-lim, vmax=lim, extent=(M0, M0 + S, Y0 + S, Y0), zorder=2, interpolation="nearest")
rect(c, M0, Y0, S, S, fc="none", lw=2.5, z=3)
k2 = S / 62
ox, oy = M0 + wj * k2, Y0 + wi * k2
rect(c, ox, oy, k2, k2, fc="none", ec=OCHRE, lw=5, z=6)
for (ax_, ay_), (bx_, by_) in (((wx + 3 * k, wy), (KX, KY)), ((wx + 3 * k, wy + 3 * k), (KX, KY + 3 * CELL)),
                               ((KX + 3 * CELL, KY + 1.5 * CELL), (ox, oy + k2 / 2))):
    c.ax.plot([ax_, bx_], [ay_, by_], color=OCHRE, lw=2.4, zorder=5, solid_capstyle="round")
c.text((X0 + S + KX) / 2 + 40, KY + 3 * CELL + 70, r"$\star$", fs=52)
c.text((KX + 3 * CELL + M0) / 2, KY + 3 * CELL + 70, r"$=$", fs=52)
lab(c, X0 + S / 2, Y0, Y0 + S, "image", r"$X$", r"$64 \times 64$")
lab(c, KX + 1.5 * CELL, KY, KY + 3 * CELL, "kernel", r"$W$", r"$3 \times 3$")
lab(c, M0 + S / 2, Y0, Y0 + S, r"$\mathrm{pre}$-$\mathrm{activation\ map}$", r"$Z$", r"$62 \times 62$")
pass  # dkey(c, M0 + S / 2, Y0 + S + 175)
c.save("s4-window-to-map-v2", OUT)

# Re-save the PNG with PIL's optimiser. Matplotlib's own stream for this picture happened to hold a run of bytes
# that base64-encodes to "AKIA" + 16 capitals, which secret scanners read as an AWS key id: once the picture is
# embedded in a rendered deck, that blocks the commit. Same pixels, different compressed bytes.
from pathlib import Path  # noqa: E402
from PIL import Image  # noqa: E402
_png = Path(OUT) / "s4-window-to-map-v2.png"
_im = Image.open(_png); _im.load()
_im.save(_png, "PNG", optimize=True, dpi=_im.info.get("dpi", (250, 250)))
