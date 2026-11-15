"""s4-web-filter-cubes (after Animated AI): kernels as 3-D blocks. Every kernel is as deep as the input (3 channels),
and each kernel makes exactly one output map, so 4 kernels give an output 4 channels deep. One colour per kernel,
and its map takes the same colour: that is the whole correspondence. One kernel's footprint on the input and the one
number it writes are shown in gold."""
from s4_web_common import *

HUES = [BLUE, TEAL, SAGE, TERRA]
c = Canvas(2300, 1000)
D = 26                       # depth step per channel (drawn up-right)


def block(x, y, w, h, n, fcs, ec=EDGE, lw=2.2):
    """n slices, back slice first; front face top-left at (x, y)."""
    for k in range(n - 1, -1, -1):
        slab(c, x + k * D, y - k * D, w, h, D, fcs[k], ec, lw=lw)


# input: 3 channels, grey
IX, IY, S = 120, 380, 420
block(IX, IY, S, S, 3, [tint("#777777", t) for t in (0.45, 0.35, 0.25)])
c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(IX, IX + S, IY + S, IY), zorder=30, interpolation="nearest",
            alpha=0.55)
# kernel 1's footprint on the input
fs = S * 3 / 16
fx, fy = IX + S * 0.30, IY + S * 0.30
rect(c, fx, fy, fs, fs, fc="none", ec=OCHRE, lw=5, z=40)
labels(c, IX + S / 2 + D, IY - 3 * D, IY + S, "input", r"$X$", r"$3 \times H \times W$")

# four kernels, each 3 x 3 x 3
KX0, KY0, KS = 900, 210, 110
for j, hcol in enumerate(HUES):
    ky = KY0 + j * 175
    block(KX0, ky, KS, KS, 3, [tint(hcol, t) for t in (0.85, 0.65, 0.45)], ec=hcol)
    c.text(KX0 - 70, ky + KS / 2, rf"$W_{j + 1}$", fs=30)
c.text(KX0 + KS / 2 + 1.5 * D, KY0 - 3 * D - 50, T("4 kernels"), fs=30)
c.text(KX0 + KS / 2 + 1.5 * D, KY0 + 3 * 175 + KS + 50, r"$\mathrm{each}\ 3 \times 3 \times 3$", fs=23,
       color=MUTED)
harrow(c, (IX + S + 3 * D + 40, IY + S / 2), (KX0 - 120, IY + S / 2), lw=3.2)
c.text((IX + S + 3 * D + KX0 - 80) / 2, IY + S / 2 - 40, r"$\star$", fs=44)

# output: 4 channels, each in its kernel's hue
OX, OY, OS = 1650, 400, 360
block(OX, OY, OS, OS, 4, [tint(h, 0.55) for h in HUES])
harrow(c, (KX0 + KS + 3 * D + 60, IY + S / 2), (OX - 40, IY + S / 2), lw=3.2)
c.text((KX0 + KS + 3 * D + OX) / 2 + 10, IY + S / 2 - 40, r"$=$", fs=44)
ux, uy = OX + OS * 0.32, OY + OS * 0.32
rect(c, ux, uy, OS / 14, OS / 14, fc=tint(OCHRE, 0.8), ec=OCHRE, lw=4, z=40)
labels(c, OX + OS / 2 + 2 * D, OY - 4 * D, OY + OS, "output: one map per kernel", r"$H$",
       r"$4 \times H' \times W'$")
# gold trace: footprint -> kernel 1 -> its map
c.ax.plot([fx + fs, KX0], [fy, KY0 + KS / 2], color=OCHRE, lw=2.4, zorder=45)
c.ax.plot([KX0 + KS + 2 * D, ux], [KY0 + KS / 2 - D, uy], color=OCHRE, lw=2.4, zorder=45)

c.save("s4-web-filter-cubes", OUT)
