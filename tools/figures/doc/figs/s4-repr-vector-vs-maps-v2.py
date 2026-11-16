"""s4-repr-vector-vs-maps-v2: what a layer hands to the next layer, with 10 units / 10 kernels.
Top: an MLP layer with 10 units outputs a row vector h (1 x 10): one number per unit.
Bottom: a conv layer with 10 kernels outputs 10 activation maps (4 x 4 each), stacked as H (10 x 4 x 4 =
C_out x H x W). Dashed lines fan from each entry h_k to its own sheet of the stack: one number -> one whole map.
Activations >= 0 (after ReLU), shared diverging scale (only the red side shows)."""
from s4_web_common import *

rng = np.random.default_rng(11)
C = 10
h = np.clip(rng.normal(0.8, 1.0, C), 0, None).round(1)
Hs = [np.clip(rng.normal(0.3, 1.0, (4, 4)), 0, None).round(1) for _ in range(C)]
LIM = max(float(np.max(Hs)), float(h.max()))
fmt = lambda v: "$0$" if v == 0 else f"${v:.1f}$"   # noqa: E731

c = Canvas(1900, 1350)
# ---- top: vector
VC = 92
VY = 180
VX0 = 420
grid(c, VX0, VY, h.reshape(1, C), VC, fcs=dcol(h.reshape(1, C), LIM), fmt=fmt, fs=24)
for k in range(C):
    c.text(VX0 + (k + .5) * VC, VY - 34, rf"$h_{{{k + 1}}}$", fs=24, color=MUTED)
c.text(110, VY + VC / 2, T("MLP"), fs=34, ha="left")
c.text(VX0 + C * VC + 50, VY + VC / 2 - 22, r"$\mathbf{h}$", fs=40, ha="left")
c.text(VX0 + C * VC + 50, VY + VC / 2 + 32, r"$1 \times 10$", fs=24, color=MUTED, ha="left")
# ---- bottom: stack of 10 maps, front = H_1 (bottom-left), back = H_10 (top-right)
MC = 62
MW = 4 * MC
off = 34
SX = VX0 + C * VC / 2 - MW / 2 - (C - 1) * off / 2
SY = 900
for k in range(C - 1, -1, -1):
    grid(c, SX + k * off, SY - k * off, Hs[k], MC, fcs=dcol(Hs[k], LIM), fmt=fmt, z=40 - 3 * k, show=False)
for k in range(C):     # one number -> one sheet: line to the middle of that sheet's top edge
    ex, ey = SX + k * off + MW / 2, SY - k * off
    c.ax.plot([VX0 + (k + .5) * VC, ex], [VY + VC + 14, ey], color=MUTED, lw=2.0, ls=(0, (4, 4)), zorder=60)
    c.ax.plot([ex], [ey], "o", ms=7, color=MUTED, zorder=61)
c.text(110, SY + MW / 2 - 4 * off, T("CNN"), fs=34, ha="left")
cx = SX + MW / 2 + (C - 1) * off / 2
c.text(cx, SY + MW + 55, r"$H$", fs=36)
c.text(cx, SY + MW + 105, r"$10 \times 4 \times 4$", fs=23, color=MUTED)
c.text(cx, SY + MW + 148, r"$C_{\mathrm{out}} \times H \times W$", fs=23, color=MUTED)
c.text(SX + MW + (C - 1) * off + 40, SY - (C - 1) * off + 20, r"$H_{10}$", fs=26, color=MUTED, ha="left")
c.text(SX - 30, SY + MW / 2, r"$H_{1}$", fs=26, color=MUTED, ha="right")
# dkey(c, SX + MW + (C - 1) * off + 250, SY + MW - 20)
c.save("s4-repr-vector-vs-maps-v2", OUT)
