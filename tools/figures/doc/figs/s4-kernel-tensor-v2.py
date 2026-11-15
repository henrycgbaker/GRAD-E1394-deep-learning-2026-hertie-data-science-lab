"""s4-kernel-tensor: how the conv vocabulary nests. Input X (C_in = 3 channels) is read by a kernel tensor W of
C_out = 4 filters; each filter is a stack of C_in slices (k x k); each filter gives one output map (channel).
Run: python s4-kernel-tensor.py [outdir]"""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
BLUE, TEAL, PLUM, OCHRE, INK, MUTED = "#5f86a8", "#5f9c92", "#8f739b", "#c9a24f", "#111111", "#808080"
GREY = "#bdbdbd"

def tint(c, a):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c); return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)

fig, ax = plt.subplots(figsize=(15, 7.8)); ax.set_xlim(0, 150); ax.set_ylim(-1, 76); ax.axis("off"); ax.set_aspect("equal")

def stack(x, y, w, h, n, dx, dy, fc, ec, lw=2.2):
    for i in reversed(range(n)):
        ax.add_patch(Rectangle((x + i * dx, y + i * dy), w, h, fc=fc[i] if isinstance(fc, list) else fc, ec=ec, lw=lw, zorder=10 - i))

def T(x, y, s, fs=17, c=INK, **kw):
    ax.text(x, y, s, fontsize=fs, color=c, ha="center", va="center", **kw)

# input X: 3 channels
chan = [tint("#d9534f", .35), tint("#5cb85c", .35), tint("#5b8fd9", .35)]
stack(6, 24, 20, 20, 3, 2.2, 2.2, chan, INK)
T(19, 16, r"$\mathbf{input}\ X$", 18); T(19, 11.5, r"$C_{\rm in}\times H\times W$", 15, MUTED)
T(19, 6, r"$\mathbf{input\ channels}\ (C_{\rm in}=3)$", 15, INK)
ax.annotate("", xy=(14, 44), xytext=(14, 55), arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2))
T(14, 59.5, r"$\mathbf{channel}$", 16); T(14, 55.8, r"$H\times W$ map", 14, MUTED)
T(34, 36, r"$\star$", 30); ax.annotate("", xy=(34, 39.5), xytext=(32, 64), arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2)); T(29, 67, r"$\mathbf{convolution}$", 16); T(30, 63.3, "", 1)

# kernel tensor: 4 filters, each 3 slices
fx, fy0, fs_, gap = 46, 6, 7, 16.5
for o in range(4):
    y = fy0 + (3 - o) * gap
    stack(fx, y, fs_, fs_, 3, 1.5, 1.5, [tint(BLUE, .25 + .2 * i) for i in range(3)], BLUE, 2.0)
    T(fx - 4.5, y + 4.5, rf"$W_{o+1}$", 16, BLUE)
    # arrow to output map o
    ax.add_patch(FancyArrowPatch((fx + 13, y + 4.5), (104, 23 + (3 - o) * 3.2 + 6),
                 arrowstyle="-|>", mutation_scale=16, color=BLUE, lw=1.6, zorder=1))
# bracket around the whole tensor
ax.add_patch(Rectangle((fx - 9, fy0 - 3), 25, 64, fc="none", ec=INK, lw=1.4, ls=(0, (5, 3))))
T(fx + 3.5, 75 - 1.5, r"$\mathbf{kernel\ tensor}\ W$", 18); T(fx + 3.5, 71, r"$C_{\rm out}\times C_{\rm in}\times k\times k$", 15, MUTED)
# call-outs: one filter, one slice
y1 = fy0 + 3 * gap
ax.annotate("", xy=(fx + 11, y1 + 7), xytext=(76, y1 + 9), arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2))
T(88, y1 + 11, r"$\mathbf{kernel\ /\ filter}$", 16); T(88, y1 + 7, r"$C_{\rm in}\times k\times k$, one per output channel", 14, MUTED)
ax.annotate("", xy=(fx + 3.5, fy0 + 1), xytext=(76, fy0 - 1), arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2))
T(88, fy0 + 1, r"$\mathbf{kernel\ slice}$", 16); T(88, fy0 - 3, r"$k\times k$, one per input channel", 14, MUTED)

# output: 4 maps
stack(106, 23, 17, 17, 4, 2.0, 3.2, [tint(PLUM, .2 + .15 * i) for i in range(4)], PLUM)
T(119, 16, r"$\mathbf{output}\ H$", 18); T(119, 11.5, r"$C_{\rm out}\times H'\times W'$", 15, MUTED)
T(119, 6, r"$\mathbf{output\ channels}\ (C_{\rm out}=4)$", 15, INK); T(119, 2, r"$=$ feature maps", 14, MUTED)
T(128, 52, r"$\mathrm{one\ channel\ per\ filter}$", 15, PLUM)
fig.tight_layout()
for e in ("png", "svg"): fig.savefig(os.path.join(OUT, f"s4-kernel-tensor-v2.{e}"), dpi=200)
print("ok")
