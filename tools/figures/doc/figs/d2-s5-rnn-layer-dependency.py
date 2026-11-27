"""d2-s5-rnn-layer-dependency: the recurrent layer drawn as a real network, unit by unit. d_x = 3 inputs, d_h = 4
hidden units (tanh), d_y = 2 outputs, for steps t-1, t, t+1.
Every x_t unit connects to every hidden unit (W_xh, blue), every hidden unit at t-1 to every hidden unit at t
(W_hh, terracotta), every hidden unit to every output (W_hy, ochre). Line width follows |w| for the weights of
d2-s5-rnn-step-matmul (W_hy is 4 x 2, hand-picked), so the identical pattern at each step is visible.
Frames -1..-4:
  1 one step alone: x_t -> h_t -> o_t, an ordinary dense layer (+ an output layer)
  2 + the recurrent inputs: h_{t-1} feeds h_t through W_hh, a dense layer with two sets of inputs
  3 unrolled to three steps (stubs from h_{t-2} and to h_{t+2})
  4 the same three weight matrices at every step (small copies of W_xh, W_hh, W_hy next to each fan)
The equation underneath builds with the picture; biases b_h, b_y live there.
Sub-frames for the slide's finer click build (same canvas; -sub-a, -sub-c, -sub-d):
  a  x_t -> h_t only (the output layer not yet drawn)
  c  frame 2's nodes, h_{t-1} present but not yet wired (no W_hh)
  d  frame 2 wired through W_hh, the note without ": a dense layer with two sets of inputs"
  e  frame 2 with every fan pale (the two sets of inputs, before either is traced)
  f  frame 2 with only the W_xh fan lit (x_t through W_xh)
  g  frame 2 with only the W_hh fan lit (h_{t-1} through W_hh); frame 2 itself then shows both, summed"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint

W_XH = np.array([[0.8, -0.5, 0.3, 0.6],
                 [-0.4, 0.9, 0.2, -0.7],
                 [0.5, 0.3, -0.8, 0.4]])
W_HH = np.array([[0.5, -0.3, 0.4, 0.2],
                 [0.3, 0.6, -0.2, -0.5],
                 [-0.4, 0.2, 0.7, 0.3],
                 [0.2, -0.4, 0.3, 0.6]])
W_HY = np.array([[0.7, -0.3],
                 [-0.5, 0.6],
                 [0.2, 0.8],
                 [0.6, -0.4]])

CW, CH = 2560, 1560
XS = [640, 1340, 2040]                 # hidden column of steps t-1, t, t+1
DXI, DYO = 250, 250                    # x column sits DXI left of the hidden column, o column DYO right
YH, YX, YO = 720, 1150, 300            # centres of the hidden, input and output columns
SP = 96                                # node spacing
RH, RX, RO = 36, 30, 32
STEP = [r"t-1", r"t", r"t+1"]


def ys(n, yc):
    return [yc + (i - (n - 1) / 2) * SP for i in range(n)]


def fan(c, xa, ya, ra, xb, yb, rb, W, color, lw0=1.2, k=3.4, alpha=0.9, z=1):
    for i, y1 in enumerate(ya):
        for j, y2 in enumerate(yb):
            p, q = np.array([xa, y1]), np.array([xb, y2])
            d = (q - p) / np.linalg.norm(q - p)
            a, b = p + d * (ra + 2), q - d * (rb + 2)
            c.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw0 + k * abs(W[i, j]), alpha=alpha, zorder=z,
                      solid_capstyle="round")


def mini(c, x0, y0, W, color, s=17):
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc=tint(color, 0.12 + 0.85 * abs(W[i, j])),
                                     ec="white", lw=1.0, zorder=8))


def step_nodes(c, k, which=("x", "h", "o")):
    X = XS[k]
    if "x" in which:
        for y in ys(3, YX):
            c.node((X - DXI, y), RX, fc="#e6e6e6", lw=3.6)
        c.text(X - DXI, YX + 2 * SP + 10, rf"$\mathbf{{x}}_{{{STEP[k]}}}$", fs=32)
    if "h" in which:
        for y in ys(4, YH):
            c.node((X, y), RH, icon="tanh", icon_color=ACT, lw=4.0)
        c.text(X + 64, YH + 2 * SP + 40, rf"$\mathbf{{h}}_{{{STEP[k]}}}$", fs=32, ha="left")
    if "o" in which:
        for y in ys(2, YO):
            c.node((X + DYO, y), RO, lw=3.6)
        c.text(X + DYO, YO - 1.5 * SP - 10, rf"$\mathbf{{o}}_{{{STEP[k]}}}$", fs=32)


PALE = 0.16                            # alpha of a fan not being traced (sub-frames e, f, g)


def step_fans(c, k, x=True, o=True, hh=True, lit=("x", "o", "hh")):
    X = XS[k]
    a = lambda n: 0.9 if n in lit else PALE                                    # noqa: E731
    if x:
        fan(c, X - DXI, ys(3, YX), RX, X, ys(4, YH), RH, W_XH, BLUE, alpha=a("x"))
    if o:
        fan(c, X, ys(4, YH), RH, X + DYO, ys(2, YO), RO, W_HY, OCHRE, alpha=a("o"))
    if hh and k > 0:
        fan(c, XS[k - 1], ys(4, YH), RH, X, ys(4, YH), RH, W_HH, TERRA, alpha=a("hh"))


def labels(c, k, hh=True, minis=False):
    X = XS[k]
    lx, ly = X - DXI - 150, YX - 120
    c.text(lx, ly, r"$\mathbf{W}_{xh}$", fs=30, color=BLUE)
    lo = (X + DYO + 60, YO)
    c.text(*lo, r"$\mathbf{W}_{hy}$", fs=30, color=OCHRE, ha="left")
    if minis:
        mini(c, lx - 34, ly + 34, W_XH, BLUE)
        mini(c, lo[0] + 135, lo[1] - 34, W_HY, OCHRE)
    if hh and k > 0:
        hx, hy = (XS[k - 1] + X) / 2 - 20, YH - 2 * SP - 30
        c.text(hx, hy, r"$\mathbf{W}_{hh}$", fs=30, color=TERRA)
        if minis:
            mini(c, hx + 82, hy - 34, W_HH, TERRA)


def stub(c, xa, xb, ghost_side):
    """Faded W_hh connections from h_{t-2} (left) or into h_{t+2} (right)."""
    for y1 in ys(4, YH):
        for y2 in ys(4, YH):
            a = (xa + (RH + 2 if ghost_side == "right" else 0), y1)
            b = (xb - (RH + 2 if ghost_side == "left" else 0), y2)
            c.ax.plot([a[0], b[0]], [a[1], b[1]], color=tint(TERRA, 0.4), lw=1.6, zorder=1, ls=(0, (4, 3)))


def equation(c, k, sub=None):
    y = CH - 70
    if sub == "a":
        c.text(CW / 2, y, r"$\mathbf{h}_t = \tanh(\mathbf{x}_t\,\mathbf{W}_{xh} + \mathbf{b}_h)$", fs=34)
        c.text(CW / 2, 60, r"$\mathrm{one\ step\ alone:\ a\ dense\ layer}$", fs=32, color=INK)
        return
    if sub in ("e", "f", "g"):
        sub = None                             # frame 2's equation and note
    if sub in ("c", "d"):
        k = 1 if sub == "c" else 2
    if k == 1:
        s = (r"$\mathbf{h}_t = \tanh(\mathbf{x}_t\,\mathbf{W}_{xh} + \mathbf{b}_h),\qquad "
             r"\mathbf{o}_t = \mathbf{h}_t\,\mathbf{W}_{hy} + \mathbf{b}_y$")
    else:
        s = (r"$\mathbf{h}_t = \tanh(\mathbf{x}_t\,\mathbf{W}_{xh} + \mathbf{h}_{t-1}\,\mathbf{W}_{hh} + \mathbf{b}_h),"
             r"\qquad \mathbf{o}_t = \mathbf{h}_t\,\mathbf{W}_{hy} + \mathbf{b}_y$")
    c.text(CW / 2, y, s, fs=34)
    note = {1: r"$\mathrm{one\ step\ alone:\ a\ dense\ layer}$",
            2: r"$\mathrm{+\ the\ previous\ state:\ a\ dense\ layer\ with\ two\ sets\ of\ inputs}$",
            3: r"$\mathrm{unrolled\ over\ three\ steps}$",
            4: r"$\mathrm{the\ same\ }\mathbf{W}_{xh},\ \mathbf{W}_{hh},\ \mathbf{W}_{hy}\mathrm{\ (and\ biases)\ at"
               r"\ every\ step}$"}[k]
    if sub in ("c", "d"):
        note = r"$\mathrm{+\ the\ previous\ state}$"
    c.text(CW / 2, 60, note, fs=32, color=INK)


def draw_sub(sub):
    c = Canvas(CW, CH)
    if sub == "a":
        step_fans(c, 1, o=False, hh=False)
        step_nodes(c, 1, which=("x", "h"))
        X = XS[1]
        c.text(X - DXI - 150, YX - 120, r"$\mathbf{W}_{xh}$", fs=30, color=BLUE)
    elif sub in ("e", "f", "g"):
        step_fans(c, 1, lit={"e": (), "f": ("x",), "g": ("hh",)}[sub])
        step_nodes(c, 0, which=("h",))
        step_nodes(c, 1)
        labels(c, 1)
    else:
        step_fans(c, 1, hh=(sub == "d"))
        step_nodes(c, 0, which=("h",))
        step_nodes(c, 1)
        labels(c, 1, hh=(sub == "d"))
    equation(c, 2, sub)
    return c


def draw(k):
    c = Canvas(CW, CH)
    if k == 1:
        step_fans(c, 1, hh=False)
        step_nodes(c, 1)
        labels(c, 1, hh=False)
    elif k == 2:
        step_fans(c, 1)
        step_nodes(c, 0, which=("h",))
        step_nodes(c, 1)
        labels(c, 1)
    else:
        stub(c, XS[0] - 330, XS[0], "left")
        stub(c, XS[2], XS[2] + 330 if XS[2] + 330 < CW else CW - 20, "right")
        for s in range(3):
            step_fans(c, s)
        for s in range(3):
            step_nodes(c, s)
            labels(c, s, minis=(k == 4))
        c.text(XS[0] - 380, YH, r"$\mathbf{h}_{t-2}$", fs=28, color=MUTED, ha="right")
    equation(c, k)
    return c


def snap(c, stem=None):
    if stem:
        c.fig.savefig(f"{OUT}/{stem}.png", dpi=250, facecolor="white")
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=90, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    draw(4).save("d2-s5-rnn-layer-dependency", OUT)
    frames = [snap(draw(k), f"d2-s5-rnn-layer-dependency-{k}") for k in (1, 2, 3, 4)]
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/d2-s5-rnn-layer-dependency.gif", save_all=True, append_images=q[1:],
              duration=[2400, 2600, 2600, 4200], loop=0, optimize=True)
    for sub in ("a", "c", "d", "e", "f", "g"):
        snap(draw_sub(sub), f"d2-s5-rnn-layer-dependency-sub-{sub}")
