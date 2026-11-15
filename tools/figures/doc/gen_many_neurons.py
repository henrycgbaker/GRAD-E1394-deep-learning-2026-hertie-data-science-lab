"""s1-many-neurons: what several neurons in one layer buy you, in 2-D input space.
(1) one neuron: one straight cut; (2) three neurons: three cuts, each region labelled by its on/off pattern
(h1 h2 h3), i.e. the input's new coordinates; (3) preview of stacking: the next layer picks the region '111'."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gen_neuron_xor import logic_axes, mark, key, dashed
from nn_style import BLUE, TEAL, PLUM, MUTED

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
A, B, C = np.array([0.45, 0.55]), np.array([2.65, 0.55]), np.array([1.55, 2.75])
LINES = [(C, A, BLUE), (B, C, TEAL), (A, B, PLUM)]
cen = (A + B + C) / 3


def side(p, a, b):                       # +1 on the triangle's side of line ab
    n = np.array([-(b - a)[1], (b - a)[0]])
    s = np.sign((cen - a) @ n)
    return np.sign((p - a) @ n) * s


def inside(p):
    return all(side(p, a, b) > 0 for a, b, _ in LINES)


rng = np.random.default_rng(7)
P = rng.uniform(0.05, 3.15, size=(260, 2))
keep = []
for p in P:
    m = min(abs(((p - a) @ np.array([-(b - a)[1], (b - a)[0]])) / np.linalg.norm(b - a)) for a, b, _ in LINES)
    if m > 0.12:
        keep.append(p)
P = np.array(keep)
cls = np.array([inside(p) for p in P]).astype(int)
idx = np.r_[np.where(cls == 1)[0][:16], np.where(cls == 0)[0][:26]]
P, cls = P[idx], cls[idx]

def full_line(a, b, lim=(-0.3, 3.4)):
    d = (b - a) / np.linalg.norm(b - a)
    return a - 6 * d, a + 6 * d

LIMS = ((-0.25, 3.45), (-0.25, 3.45))
fig, axs = plt.subplots(1, 3, figsize=(17.5, 7.0), dpi=150)
fig.subplots_adjust(left=0.04, right=0.98, bottom=0.24, top=0.88, wspace=0.28)
titles = [r"$\mathrm{1\ neuron:\ 1\ cut,\ 2\ regions}$", r"$\mathrm{2\ neurons:\ 2\ cuts,\ 4\ regions}$",
          r"$\mathrm{3\ neurons:\ 3\ cuts,\ 7\ regions}$"]
box = dict(boxstyle="round,pad=0.18", fc="white", ec="#bbbbbb", lw=1.0)
NAMES = [r"$h_1$", r"$h_2$", r"$h_3$"]
NAMEPOS = [((0.62, 3.25), "right"), ((2.55, 3.25), "left"), ((3.42, A[1] + 0.12), "right")]
SPOTS = {0: [cen, (C + A) / 2 + [-0.7, 0.55]],
         1: [cen, (C + A) / 2 + [-0.7, 0.55], (B + C) / 2 + [0.6, 0.3], C + [0, 0.42]],
         2: [cen, (A + B) / 2 + [0, -0.45], (B + C) / 2 + [0.6, 0.3], (C + A) / 2 + [-0.7, 0.55],
             C + [0, 0.42], A + [-0.38, -0.42], B + [0.38, -0.42]]}
for k, ax in enumerate(axs):
    logic_axes(ax, titles[k], ticks=((), ()), lims=LIMS)
    ax.set_title(titles[k], fontsize=24, pad=10)
    for j, (a_, b_, col) in enumerate(LINES[:k + 1]):
        p, q = full_line(a_, b_)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=3.6, zorder=3)
        (nx, ny), ha = NAMEPOS[j]
        ax.text(nx, ny, NAMES[j], fontsize=22, color=col, ha=ha)
    for p, c_ in zip(P, cls):
        mark(ax, p[0], p[1], c_)
    for xy in SPOTS[k]:
        lab = "".join("1" if side(np.array(xy), a_, b_) > 0 else "0" for a_, b_, _ in LINES[:k + 1])
        ax.text(xy[0], xy[1], lab, fontsize=17, ha="center", va="center", bbox=box, zorder=8, family="DejaVu Sans Mono")
    ax.set_xlim(*LIMS[0]); ax.set_ylim(*LIMS[1])
key(fig, y=0.02)
fig.savefig(f"{OUT}/s1-many-neurons.png", dpi=220, facecolor="white")
fig.savefig(f"{OUT}/s1-many-neurons.svg", facecolor="white")
