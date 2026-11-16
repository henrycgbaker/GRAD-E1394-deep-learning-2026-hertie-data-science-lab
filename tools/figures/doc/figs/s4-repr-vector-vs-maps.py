"""s4-repr-vector-vs-maps: what a layer hands to the next layer.
Top: an MLP (dense) layer with 4 units outputs a row vector h (1 x 4): one number per unit.
Bottom: a conv layer with 4 kernels outputs 4 activation maps H_1..H_4 (each 4 x 4): one whole map per kernel,
stacked as H (4 x 4 x 4 = C_out x H x W). Dashed connectors: each number of h <-> one map of H.
Activations are >= 0 (after ReLU), on the shared diverging scale (only the red side shows); text kept minimal."""
from s4_web_common import *

rng = np.random.default_rng(7)
C = 4
h = np.array([1.2, 0.0, 2.4, 0.6])
Hs = [np.clip(rng.normal(0.3, 1.0, (4, 4)), 0, None).round(1) for _ in range(C)]
LIM = max(float(np.max(Hs)), float(h.max()))
fmt = lambda v: "$0$" if v == 0 else f"${v:.1f}$"   # noqa: E731

c = Canvas(2550, 1150)
MC = 60                 # map cell
MW = 4 * MC
GAP = 120
X0 = 330
XS = [X0 + k * (MW + GAP) for k in range(C)]            # left edge of each map
CX = [x + MW / 2 for x in XS]                           # centres
# ---- top: MLP vector, contiguous, centred over the maps
VC = 110
VY = 190
MID = (CX[0] + CX[-1]) / 2
VX = [MID - 2 * VC + k * VC for k in range(C)]
grid(c, VX[0], VY, h.reshape(1, C), VC, fcs=dcol(h.reshape(1, C), LIM), fmt=fmt, fs=30)
for k in range(C):
    c.text(VX[k] + VC / 2, VY - 36, rf"$h_{k + 1}$", fs=26, color=MUTED)
c.text(110, VY + VC / 2, T("MLP"), fs=34, ha="left")
c.text(VX[-1] + VC + 60, VY + VC / 2 - 22, r"$\mathbf{h}$", fs=40, ha="left")
c.text(VX[-1] + VC + 60, VY + VC / 2 + 32, r"$1 \times 4$", fs=24, color=MUTED, ha="left")
# ---- bottom: CNN maps (colour only)
MY = 560
for k in range(C):
    grid(c, XS[k], MY, Hs[k], MC, fcs=dcol(Hs[k], LIM), fmt=fmt, show=False)
    c.text(CX[k], MY + MW + 50, rf"$H_{k + 1}$", fs=30)
    c.text(CX[k], MY + MW + 98, r"$4 \times 4$", fs=21, color=MUTED)
    c.ax.plot([VX[k] + VC / 2, CX[k]], [VY + VC + 16, MY - 18], color=MUTED, lw=2.2, ls=(0, (4, 4)), zorder=1)
c.text(110, MY + MW / 2, T("CNN"), fs=34, ha="left")
# ---- stacked H on the right
SX = XS[-1] + MW + 230
off = 30
c.text(SX - 120, MY + MW / 2, r"$=$", fs=46)
for k in range(C - 1, -1, -1):
    grid(c, SX + k * off, MY - k * off, Hs[k], MC, fcs=dcol(Hs[k], LIM), fmt=fmt, z=12 - 3 * k, show=False)
c.text(SX + MW / 2 + 1.5 * off, MY + MW + 50, r"$H$", fs=34)
c.text(SX + MW / 2 + 1.5 * off, MY + MW + 98, r"$4 \times 4 \times 4$", fs=21, color=MUTED)
c.text(SX + MW / 2 + 1.5 * off, MY + MW + 140, r"$C_{\mathrm{out}} \times H \times W$", fs=21, color=MUTED)
# dkey(c, SX + MW / 2, MY + MW + 200)
c.save("s4-repr-vector-vs-maps", OUT)
