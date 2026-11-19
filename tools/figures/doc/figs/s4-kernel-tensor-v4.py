"""s4-kernel-tensor-v4: v3 (house style) with v2's labels back and a cleaner layout.
- arrows: all four leave the kernel column at the same x and land at the same x, spread evenly down the front
  output sheet (as in v2), same weight and head;
- labels as in v2: convolution (star), channel (H x W map), kernel tensor W, kernel / filter (C_in x k x k, one per
  output channel), kernel slice (k x k, one per input channel), input X (input channels, C_in = 3), output Z
  (output channels, C_out = 4, = feature maps, one channel per filter);
- bigger kernels, more air, thin grey leader lines for the term labels.
Colours as v3: input channels in the R/G/B tints (real tile), kernel slices in the same tints, pre-activation maps
on the shared blue-white-red scale."""
from s4_web_common import *

COL = [TERRA, SAGE, BLUE]            # R, G, B
CH = ["R", "G", "B"]
X = TILE.astype(float) / 255.0
LEAD = dict(color="#8a8f96", lw=1.8)


def chan_img(v, col):
    h = col.lstrip("#")
    cc = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255
    t = 0.25 + 0.75 * (1 - v)
    return np.clip(1 + (cc - 1) * t[..., None], 0, 1)


def img(c, a, x, y, w, h, z):
    c.ax.imshow(a, extent=[x, x + w, y + h, y], zorder=z, interpolation="nearest")


def lead(c, p, q):
    c.ax.plot([p[0], q[0]], [p[1], q[1]], zorder=20, solid_capstyle="round", **LEAD)


def term(c, x, y, name, desc, ha="center"):
    c.text(x, y, T(name), fs=27, ha=ha)
    c.text(x, y + 44, desc, fs=22, color=MUTED, ha=ha)


K = [np.array([[-1, 0, 1]] * 3), np.array([[-1, 0, 1]] * 3).T,
     np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]), np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]])]
Z = [sum(corr(X[..., ch], k) for ch in range(3)) for k in K]

c = Canvas(3150, 1700)
MID, TYT = 860, 80

# ---- input X
S, OFF = 320, 70
IX, IY = 170, MID - S / 2 + 40
for ch in (2, 1, 0):
    x, y = IX + ch * OFF, IY - ch * OFF
    img(c, chan_img(X[..., ch], COL[ch]), x, y, S, S, z=10 - 3 * ch)
    rect(c, x, y, S, S, fc="none", ec=COL[ch], lw=5, z=11 - 3 * ch)
    c.text(x + S + 30, y + S - 26, rf"$\mathrm{{{CH[ch]}}}$", fs=34, color=COL[ch])
icx = IX + S / 2 + OFF
c.text(icx, TYT, T("input"), fs=32)
c.text(icx, IY + S + 60, r"$X$", fs=38)
c.text(icx, IY + S + 122, r"$C_{\mathrm{in}} \times H \times W$", fs=24, color=MUTED)
c.text(icx, IY + S + 175, T("input channels") + r"$\ (C_{\mathrm{in}} = 3)$", fs=23, color=MUTED)
# channel: one sheet
bx, by = IX + 2 * OFF, IY - 2 * OFF
term(c, bx + S / 2, by - 150, "channel", r"$H \times W$" + T(" map"))
lead(c, (bx + S / 2, by - 84), (bx + S / 2, by - 4))

# ---- convolution
SX = IX + S + 2 * OFF + 175
c.text(SX, MID + 40, r"$\star$", fs=66)
c.text(SX, MID - 40, T("convolution"), fs=24, color=MUTED)

# ---- kernel tensor W
KC, KO = 46, 20
KS = 3 * KC
KX = 1160
ys = [MID - 450, MID - 150, MID + 150, MID + 450]
PX0, PX1 = KX - 130, KX + KS + 2 * KO + 60
PY0, PY1 = ys[0] - KS / 2 - 2 * KO - 50, ys[-1] + KS / 2 + 60
c.ax.add_patch(FancyBboxPatch((PX0, PY0), PX1 - PX0, PY1 - PY0, boxstyle="round,pad=0,rounding_size=26",
                              fc="#f2f3f5", ec="none", zorder=0))
for o, y in enumerate(ys):
    for ch in (2, 1, 0):
        grid(c, KX + ch * KO, y - KS / 2 - ch * KO + KO, np.zeros((3, 3)), KC,
             fcs=[[tint(COL[ch], 0.45)] * 3 for _ in range(3)], show=False, z=10 - 3 * ch, outline_lw=2.8, lw=1.3)
    c.text(KX - 66, y + KO / 2, rf"$W_{o + 1}$", fs=32)
kcx = (PX0 + PX1) / 2
c.text(kcx, TYT, T("kernel tensor"), fs=32)
c.text(kcx, PY1 + 60, r"$W$", fs=38)
c.text(kcx, PY1 + 122, r"$C_{\mathrm{out}} \times C_{\mathrm{in}} \times k \times k$", fs=24, color=MUTED)
# kernel / filter: W_1 as a whole (label up-right, above the arrows)
TX = PX1 + 70
term(c, TX, ys[0] - 230, "kernel / filter", r"$C_{\mathrm{in}} \times k \times k$" + T(", one per output channel"), ha="left")
lead(c, (TX - 14, ys[0] - 228), (KX + KS + 2 * KO + 4, ys[0] - KS / 2 - KO + 12))
# kernel slice: the front slice of W_4 (label down-right, below the arrows)
term(c, TX, ys[-1] + 200, "kernel slice", r"$k \times k$" + T(", one per input channel"), ha="left")
lead(c, (TX - 14, ys[-1] + 200), (KX + KS - 4, ys[-1] + KS / 2 + KO - 4))

# ---- output Z
lim = max(np.percentile(np.abs(z), 98) for z in Z)
OS, OO = 300, 42
OX, OY = 2330, MID - OS / 2 + 70
for o in (3, 2, 1, 0):
    x, y = OX + o * OO, OY - o * OO
    img(c, DMAP(np.clip((Z[3 - o] / lim + 1) / 2, 0, 1)), x, y, OS, OS, z=10 - 2 * o)
    rect(c, x, y, OS, OS, fc="none", ec=EDGE, lw=3, z=11 - 2 * o)
# arrows: same start x, same end x, evenly spread down the front sheet's left edge
AX0, AX1 = PX1 + 40, OX - 40
ends = np.linspace(OY + 0.18 * OS, OY + 0.82 * OS, 4)
for o in range(4):
    harrow(c, (AX0, ys[o] + KO / 2), (AX1, ends[o]), lw=3, z=1)
ocx = OX + OS / 2 + 1.5 * OO
c.text(ocx, TYT, T("output channels"), fs=32)
c.text(ocx, TYT + 46, r"$\mathrm{=\ feature\ maps\ (pre}\text{-}\mathrm{activation)}$", fs=22, color=MUTED)
c.text(OX + 3 * OO + OS / 2, OY - 3 * OO - 40, T("one channel per filter"), fs=22, color=MUTED)
c.text(ocx, OY + OS + 60, r"$Z$", fs=38)
c.text(ocx, OY + OS + 122, r"$C_{\mathrm{out}} \times H' \times W'$", fs=24, color=MUTED)
c.text(ocx, OY + OS + 175, T("output channels") + r"$\ (C_{\mathrm{out}} = 4)$", fs=23, color=MUTED)

c.save("s4-kernel-tensor-v4", OUT)
