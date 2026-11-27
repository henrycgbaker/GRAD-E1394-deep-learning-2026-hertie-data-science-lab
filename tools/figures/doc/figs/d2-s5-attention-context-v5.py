"""d2-s5-attention-context-v5 (Henry, 2026-11-26): as v4 but the curve sets alternate: c_1 as in v2 (short arcs
straight in), c_2 over the top of the decoder, c_3 underneath, c_4 over, ... each layer further out than the last.
v4: v2 look, additive per click (curves into every c_t so far; earlier ones faded); otherwise as v3 below.
v3: the attention counterpart of d2-s5-static-context-v2, one click
per decoder step. Same decoder (imported from d2-s5-static-context / d2-s5-seq2seq-run), the encoder states h_1..h_5
all kept (left), and every step its own context c_t = sum_k alpha_tk h_k, alpha_t = softmax(s_{t-1} . h_k).
Frame t (1..6): faint plum curves from every h_k into c_t, each as wide as alpha_tk and labelled on the curve
itself; the curves run down into five separate lanes under the input words, so they never overlap, then rise
into c_t. Earlier c's keep their boxes. The c strips are shaded on their own scale (max |value| over all c_t),
so the different mixes show as different greys. Writes d2-s5-attention-context-v3-1..6.png, .gif, .png (= 6)."""
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, PLUM, INK, tint

spec = importlib.util.spec_from_file_location("sc", os.path.join(HERE, "d2-s5-static-context.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
s2s = m.s2s
strip, arr, tok, SC = m.strip, m.arr, m.tok, m.SC

NAME = "d2-s5-attention-context-v5"
HK = np.array(s2s.H[1:])
A = []
for t in range(m.N):
    z = HK @ s2s.S_[t]
    a = np.exp(z - z.max()); A.append(a / a.sum())
CT = np.array([a @ HK for a in A])
CSCALE = np.abs(CT).max()
RING = tint(PLUM, 0.75)
SHIFT = 260
XS = [x + SHIFT for x in m.XS]
W_, H_ = m.W_ + SHIFT, m.H_ + 110
LANE0, LANE_D = m.Y_IN + 62, 30                   # five lanes under the input words
S = SC * 0.9
TOP = 230
YH = [m.YS - 2 * 46 + 46 * k for k in range(5)]   # encoder rows


def cstrip(c, x, y, vals, s):
    x0 = x - 2 * s
    for j, v in enumerate(vals):
        g = 0.94 - 0.62 * (np.clip(v / CSCALE, -1, 1) + 1) / 2
        c.ax.add_patch(Rectangle((x0 + j * s, y - s / 2), s, s, fc=(g, g, g), ec="#9a9a9a", lw=1.4, zorder=3))


def curves(c, t, now):
    """Curves from every h_k into c_t. t = 0: short arcs straight in (as v2). Then alternating: odd t over the top
    of the decoder (entering c_t from above), even t underneath (entering from below), each layer further out."""
    xc, yc, s = XS[t] + 92, m.Y_IN - 105, SC * 0.6
    x0 = m.XC + 2 * S + 10
    col = tint(PLUM, 0.55 if now else 0.2)
    for k in range(5):
        a = A[t][k]
        p0 = np.array([x0, YH[k]])
        if t == 0:
            p3 = np.array([xc - 2 * s - 8, yc])
            mid = (p0 + p3) / 2
            c1 = c2 = mid + np.array([0, 0.18 * np.linalg.norm(p3 - p0)])
        elif t % 2:
            layer = (t - 1) // 2
            Y = m.Y_OUT - 170 - 55 * layer - 14 * (4 - k)
            xe = xc + 44 + 5 * (4 - k)                 # come down right of the output word and the state
            p3 = np.array([xc + 14 + 4 * k, yc - s / 2 - 8])
            c1, c2 = np.array([x0 + 0.25 * (xe - x0), Y]), np.array([xe, Y])
        else:
            layer = t // 2 - 1
            Y = m.Y_IN + 110 + 60 * layer + 14 * k
            xe = xc - 12 + 6 * k
            p3 = np.array([xe, yc + s / 2 + 8])
            c1, c2 = np.array([x0 + 0.25 * (xe - x0), Y]), np.array([xe, Y])
        c.ax.add_patch(FancyArrowPatch(path=Path([tuple(p0), tuple(c1), tuple(c2), tuple(p3)],
                                                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                                       arrowstyle="-|>", mutation_scale=10 + 24 * a, lw=1 + 12 * a, color=col,
                                       zorder=2 if now else 1))
        if now:
            u = (0.30 + 0.09 * k) if t == 0 else ((0.22 + 0.11 * k) if t % 2 else (0.26 + 0.13 * k))
            pt = (1 - u) ** 3 * p0 + 3 * u * (1 - u) ** 2 * c1 + 3 * u ** 2 * (1 - u) * c2 + u ** 3 * p3
            c.text(pt[0], pt[1], rf"$\alpha_{{{t + 1}{k + 1}}} = {a:.2f}$", fs=15, color=PLUM, z=10,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))


def frame(n):
    c = Canvas(W_, H_ + TOP)
    c.ax.set_ylim(H_, -TOP)                        # room above for the over-the-top curves
    c.fig.canvas.draw()
    for k, y in enumerate(YH):
        strip(c, m.XC, y, HK[k], S=S)
        c.text(m.XC - 2 * S - 12, y, rf"$h_{k + 1}$", fs=19, ha="right", color=INK)
    c.ax.add_patch(FancyBboxPatch((m.XC - 2 * S - 8, YH[0] - S / 2 - 8), 4 * S + 16, YH[-1] - YH[0] + S + 16,
                                  boxstyle="round,pad=0,rounding_size=10", fc="none", ec=RING, lw=4, zorder=9))
    c.text(m.XC, YH[0] - S / 2 - 40, r"$\mathrm{all\ kept}$", fs=22, color=PLUM, z=10)
    prev = m.XC + 2 * S
    for t in range(m.N):
        x = XS[t]
        arr(c, (prev + 6, m.YS), (x - 2 * SC - 6, m.YS), m.DARK if t == 0 else TERRA)
        strip(c, x, m.YS, s2s.S_[t + 1])
        c.text(x - 2 * SC + 2, m.YS - 46, rf"$s_{t + 1}$", fs=24, ha="left", color=INK)
        c.text(x, m.Y_IN, tok(m.INS[t]), fs=24, color=INK)
        arr(c, (x, m.Y_IN - 30), (x, m.YS + SC / 2 + 6), BLUE)
        arr(c, (x, m.YS - SC / 2 - 6), (x, m.Y_OUT + 30), OCHRE)
        c.text(x, m.Y_OUT, tok(s2s.TGT[t]), fs=24, color=INK)
        xc, yc, s = x + 92, m.Y_IN - 105, SC * 0.6
        if t < n:
            cstrip(c, xc, yc, CT[t], s)
            c.ax.add_patch(FancyBboxPatch((xc - 2 * s - 6, yc - s / 2 - 6), 4 * s + 12, s + 12,
                                          boxstyle="round,pad=0,rounding_size=6", fc="none", ec=RING,
                                          lw=3.2, zorder=9))
            c.text(xc + 52, yc, rf"$c_{t + 1}$", fs=20, color=PLUM, ha="left")
            arr(c, (xc - 20, yc - s / 2 - 8), (x + 2 * SC - 14, m.YS + SC / 2 + 6), PLUM, lw=2.6, head=18)
        prev = x + 2 * SC
    for t in range(n):
        curves(c, t, t == n - 1)
    c.text((XS[0] + XS[-1]) / 2, H_ - 34, r"$\mathrm{each\ step\ its\ own}\ c_t = \alpha_{t1} h_1 + \cdots + \alpha_{t5} h_5$",
           fs=22, color=PLUM)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for n in range(1, m.N + 1):
        cv = frame(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    frame(m.N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600] * 5 + [4200], loop=0,
              optimize=True)
    print(np.round(np.array(A), 2).tolist())
