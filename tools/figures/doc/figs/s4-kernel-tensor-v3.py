"""s4-kernel-tensor-v3: v2 (the roadmap figure: input -> kernel tensor -> output channels) redrawn in house style.
Left: the EuroSAT road tile X split into its three channels (R, G, B), stacked up-right as in the 'colour adds a
dimension' figure. Middle: the kernel tensor W = four kernels W_1..W_4, each a stack of three 3x3 slices, one per
input channel, tinted R/G/B as in s4-channels-in-out-rgb. Right: the four pre-activation feature maps Z they give
(real cross-correlations of the tile, on the shared blue-white-red scale), stacked = the output channels.
Text: title above, symbol below, dims smaller below that; the terms live in the caption."""
from s4_web_common import *

COL = [TERRA, SAGE, BLUE]            # R, G, B
CH = ["R", "G", "B"]
X = TILE.astype(float) / 255.0        # 64 x 64 x 3


def chan_img(v, col):
    """One channel as a monochrome image in that channel's hue (dark = low, light = high)."""
    h = col.lstrip("#")
    cc = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255
    t = 0.25 + 0.75 * (1 - v)          # how much of the colour to mix in
    return np.clip(1 + (cc - 1) * t[..., None], 0, 1)


def img(c, a, x, y, w, h, z):
    c.ax.imshow(a, extent=[x, x + w, y + h, y], zorder=z, interpolation="nearest")


# four 3x3 kernels, applied to every channel (summed), giving four maps
K = [np.array([[-1, 0, 1]] * 3),                       # vertical edges
     np.array([[-1, 0, 1]] * 3).T,                     # horizontal edges
     np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]),   # one diagonal
     np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]])]   # the other diagonal
Z = [sum(corr(X[..., ch], k) for ch in range(3)) for k in K]

c = Canvas(2550, 1520)
MID = 760
TYT = 70

# ---- input X: three channel sheets
S, OFF = 300, 72
IX, IY = 150, MID - S / 2 + 40
for ch in (2, 1, 0):
    x, y = IX + ch * OFF, IY - ch * OFF
    img(c, chan_img(X[..., ch], COL[ch]), x, y, S, S, z=10 - 3 * ch)
    rect(c, x, y, S, S, fc="none", ec=COL[ch], lw=5, z=11 - 3 * ch)
    c.text(x + S + 30, y + S - 26, rf"$\mathrm{{{CH[ch]}}}$", fs=34, color=COL[ch])
labels(c, IX + S / 2 + OFF, TYT + 48, IY + S, title="input", sym=r"$X$",
       dims=r"$C_{\mathrm{in}} \times H \times W$")
c.text(IX + S / 2 + OFF, IY + S + 52 + 58 + 56, r"$C_{\mathrm{in}} = 3$", fs=23, color=MUTED)

# ---- the convolution
c.text(IX + S + 2 * OFF + 150, MID + 40, r"$\star$", fs=60)

# ---- kernel tensor W: four kernels, each three slices
KC, KO = 34, 16                      # cell size, slice offset
KS = 3 * KC
KX = 990
ys = [MID - 450, MID - 160, MID + 130, MID + 420]
c.ax.add_patch(FancyBboxPatch((KX - 120, ys[0] - KS / 2 - 2 * KO - 50), KS + 2 * KO + 190,
                              ys[-1] - ys[0] + KS + 2 * KO + 100,
                              boxstyle="round,pad=0,rounding_size=24", fc="#f2f3f5", ec="none", zorder=0))
for o, y in enumerate(ys):
    for ch in (2, 1, 0):
        grid(c, KX + ch * KO, y - KS / 2 - ch * KO + KO, np.zeros((3, 3)), KC,
             fcs=[[tint(COL[ch], 0.45)] * 3 for _ in range(3)], show=False, z=10 - 3 * ch, outline_lw=2.6, lw=1.2)
    c.text(KX - 62, y + KO / 2, rf"$W_{o + 1}$", fs=30)
labels(c, KX + KS / 2 + KO, TYT + 48, ys[-1] + KS / 2 + 50, title="kernel tensor", sym=r"$W$",
       dims=r"$C_{\mathrm{out}} \times C_{\mathrm{in}} \times k \times k$")

# ---- output Z: four feature maps, stacked
lim = max(np.percentile(np.abs(z), 98) for z in Z)
OS, OO = 280, 40
OX, OY = 1720, MID - OS / 2 + 60
for o in (3, 2, 1, 0):
    x, y = OX + o * OO, OY - o * OO
    img(c, DMAP(np.clip((Z[o] / lim + 1) / 2, 0, 1)), x, y, OS, OS, z=10 - 2 * o)
    rect(c, x, y, OS, OS, fc="none", ec=EDGE, lw=3, z=11 - 2 * o)
    # map o comes from kernel W_{4-o}: top kernel -> back map, so arrows do not cross
    k = 3 - o
    harrow(c, (KX + KS + 2 * KO + 60, ys[k] + KO / 2), (x - 26, y + OO / 2 if o else y + OS / 2), lw=3, z=1)
labels(c, OX + OS / 2 + 1.5 * OO, TYT + 48, OY + OS, title="feature maps", sym=r"$Z$",
       dims=r"$C_{\mathrm{out}} \times H' \times W'$")
c.text(OX + OS / 2 + 1.5 * OO, TYT + 46, r"$\mathrm{(pre}\text{-}\mathrm{activation)}$", fs=21, color=MUTED)
c.text(OX + OS / 2 + 1.5 * OO, OY + OS + 52 + 58 + 56, r"$C_{\mathrm{out}} = 4$", fs=23, color=MUTED)

c.save("s4-kernel-tensor-v3", OUT)
