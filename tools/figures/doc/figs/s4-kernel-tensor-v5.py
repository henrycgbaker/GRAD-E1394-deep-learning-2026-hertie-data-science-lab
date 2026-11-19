"""s4-kernel-tensor-v5: v4 with v2's label placement (one-off break from the house title-above rule, at Henry's request),
v2's dashed box round the kernel tensor instead of the grey panel, and the output titled 'feature maps' with Z / H below.
v4: v3 (house style) with v2's labels back and a cleaner layout.
- arrows: all four leave the kernel column at the same x and land at the same x, spread evenly down the front
  output sheet (as in v2), same weight and head;
- labels as in v2: convolution (star), channel (H x W map), kernel tensor W, kernel / filter (C_in x k x k, one per
  output channel), kernel slice (k x k, one per input channel), input X (input channels, C_in = 3), output Z
  (output channels, C_out = 4, = feature maps, one channel per filter);
- bigger kernels, more air, thin grey leader lines for the term labels.
Colours as v3: input channels in the R/G/B tints (real tile), kernel slices in the same tints, pre-activation maps
on the shared blue-white-red scale."""
from s4_web_common import *
from matplotlib.patches import Rectangle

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

B = lambda s: r"$\mathbf{" + s.replace(" ", r"\ ") + "}$"          # bold roman, as v2's labels
c = Canvas(3150, 1640)
MID = 860

# ---- input X
S, OFF = 320, 70
IX, IY = 160, MID - S / 2 + 40
for ch in (2, 1, 0):
    x, y = IX + ch * OFF, IY - ch * OFF
    img(c, chan_img(X[..., ch], COL[ch]), x, y, S, S, z=10 - 3 * ch)
    rect(c, x, y, S, S, fc="none", ec=COL[ch], lw=5, z=11 - 3 * ch)
    c.text(x + S + 30, y + S - 26, rf"$\mathrm{{{CH[ch]}}}$", fs=34, color=COL[ch])
icx = IX + S / 2 + OFF
c.text(icx, 1255, B("input") + r"$\ X$", fs=34)
c.text(icx, 1345, r"$C_{\mathrm{in}} \times H \times W$", fs=26, color=MUTED)
c.text(icx, 1455, B("input channels") + r"$\ (C_{\mathrm{in}} = 3)$", fs=25)
# channel: the back sheet
bx, by = IX + 2 * OFF, IY - 2 * OFF
c.text(bx + S / 2, by - 235, B("channel"), fs=27)
c.text(bx + S / 2, by - 165, r"$H \times W$" + T(" map"), fs=25, color=MUTED)
lead(c, (bx + S / 2, by - 125), (bx + S / 2, by - 4))

# ---- convolution: star with the label up-left and a leader, as v2
SX, SY = IX + S + 2 * OFF + 150, MID + 40
c.text(SX, SY, r"$\star$", fs=66)
c.text(SX - 90, 215, B("convolution"), fs=27)
lead(c, (SX - 110, 280), (SX - 6, SY - 60))

# ---- kernel tensor W in a dashed box, title + dims above
KC, KO = 46, 20
KS = 3 * KC
KX = 1040
ys = [MID - 450, MID - 150, MID + 150, MID + 450]
PX0, PX1 = KX - 140, KX + KS + 2 * KO + 70
PY0, PY1 = ys[0] - KS / 2 - 2 * KO - 45, ys[-1] + KS / 2 + 55
c.ax.add_patch(Rectangle((PX0, PY0), PX1 - PX0, PY1 - PY0, fc="none", ec=EDGE, lw=3, ls=(0, (5, 4)), zorder=1))
for o, y in enumerate(ys):
    for ch in (2, 1, 0):
        grid(c, KX + ch * KO, y - KS / 2 - ch * KO + KO, np.zeros((3, 3)), KC,
             fcs=[[tint(COL[ch], 0.45)] * 3 for _ in range(3)], show=False, z=10 - 3 * ch, outline_lw=2.8, lw=1.3)
    c.text(KX - 70, y + KO / 2, rf"$W_{o + 1}$", fs=32)
kcx = (PX0 + PX1) / 2
c.text(kcx, PY0 - 130, B("kernel tensor") + r"$\ W$", fs=34)
c.text(kcx, PY0 - 62, r"$C_{\mathrm{out}} \times C_{\mathrm{in}} \times k \times k$", fs=26, color=MUTED)
# kernel / filter (top right) and kernel slice (bottom right), with leaders, as v2
TX = PX1 + 440
c.text(TX, PY0 - 10, B("kernel / filter"), fs=27)
c.text(TX, PY0 + 70, r"$C_{\mathrm{in}} \times k \times k$" + T(", one per output channel"), fs=25, color=MUTED)
lead(c, (TX - 455, PY0 + 74), (KX + KS + 2 * KO + 4, ys[0] - KS / 2 - KO + 40))
c.text(TX, PY1 - 70, B("kernel slice"), fs=27)
c.text(TX, PY1 + 10, r"$k \times k$" + T(", one per input channel"), fs=25, color=MUTED)
lead(c, (TX - 345, PY1 + 10), (KX + KS - 4, ys[-1] + KS / 2 + KO - 4))

# ---- output: feature maps Z / H
lim = max(np.percentile(np.abs(z), 98) for z in Z)
OS, OO = 320, 44
OX, OY = 2240, MID - OS / 2 + 60
for o in (3, 2, 1, 0):
    x, y = OX + o * OO, OY - o * OO
    img(c, DMAP(np.clip((Z[3 - o] / lim + 1) / 2, 0, 1)), x, y, OS, OS, z=10 - 2 * o)
    rect(c, x, y, OS, OS, fc="none", ec=EDGE, lw=3, z=11 - 2 * o)
AX0, AX1 = PX1 - 30, OX - 40
ends = np.linspace(OY + 0.18 * OS, OY + 0.82 * OS, 4)
for o in range(4):
    harrow(c, (KX + KS + 2 * KO + 40, ys[o] + KO / 2), (AX1, ends[o]), lw=3, z=1)
ocx = OX + OS / 2 + 1.5 * OO
c.text(OX + 3 * OO + OS / 2 + 60, OY - 3 * OO - 55, T("one channel per filter"), fs=25, color=MUTED)
c.text(ocx, 1255, B("feature maps"), fs=34)
c.text(ocx, 1330, r"$Z\ /\ H$", fs=34)
c.text(ocx, 1405, r"$C_{\mathrm{out}} \times H' \times W'$", fs=26, color=MUTED)
c.text(ocx, 1495, B("output channels") + r"$\ (C_{\mathrm{out}} = 4)$", fs=25)

c.save("s4-kernel-tensor-v5", OUT)
