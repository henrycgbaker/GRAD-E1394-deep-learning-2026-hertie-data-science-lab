"""d2-s5-attention-context-v7 (Henry, 2026-11-26): the transformer version of d2-s5-attention-context-v6. No decoder
chain: each output position has its own vector (no recurrence arrows between positions), its query comes from its
own input word, and its context c_t = sum_k alpha_tk h_k is a mix of ALL the kept encoder vectors h_1..h_5,
alpha_t = softmax(q_t . h_k), q_t = E[y_{t-1}] W_Q (W_Q random, seed 7; inputs and encoder vectors from
d2-s5-seq2seq-run). In training the whole target is known, so every c_t is computed at once.
Frame 1: c_1's arcs only, labelled alpha_1k. Frame 2: all six sets at once (gentle alternating wave, as v6),
'... all at once!' over the centre. Writes d2-s5-attention-context-v7-1..2.png, .gif, .png (= 2)."""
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
from d2_common import Canvas, OUT, BLUE, OCHRE, PLUM, INK, tint

spec = importlib.util.spec_from_file_location("sc", os.path.join(HERE, "d2-s5-static-context.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
s2s = m.s2s
strip, arr, tok, SC = m.strip, m.arr, m.tok, m.SC

NAME = "d2-s5-attention-context-v7"
HK = np.array(s2s.H[1:])
W_Q = np.random.default_rng(7).normal(0, 1.0, (s2s.DX, s2s.DH))
Q = np.array([s2s.E_tgt[w] @ W_Q for w in m.INS])          # one query per output position, from its own input
A = []
for q in Q:
    z = HK @ q
    a = np.exp(z - z.max()); A.append(a / a.sum())
CT = np.array([a @ HK for a in A])
CSCALE = np.abs(CT).max()
RING = tint(PLUM, 0.75)
SHIFT = 260
XS = [x + SHIFT for x in m.XS]
TOP = 40
W_, H_ = m.W_ + SHIFT, m.H_ + 60
S = SC * 0.9
YH = [m.YS - 2 * 46 + 46 * k for k in range(5)]


def cstrip(c, x, y, vals, s):
    x0 = x - 2 * s
    for j, v in enumerate(vals):
        g = 0.94 - 0.62 * (np.clip(v / CSCALE, -1, 1) + 1) / 2
        c.ax.add_patch(Rectangle((x0 + j * s, y - s / 2), s, s, fc=(g, g, g), ec="#9a9a9a", lw=1.4, zorder=3))


def curves(c, t, labels):
    xc, yc, s = XS[t] + 92, m.Y_IN - 105, SC * 0.6
    x0 = m.XC + 2 * S + 10
    sign = 1 if t % 2 == 0 else -1
    for k in range(5):
        a = A[t][k]
        p0 = np.array([x0, YH[k]])
        p2 = np.array([xc - 2 * s - 8, yc]) if sign > 0 else np.array([xc - 2 * s + 4, yc - s / 2 - 6])
        d = np.linalg.norm(p2 - p0)
        ctrl = (p0 + p2) / 2 + np.array([0, sign * (0.06 + 0.04 * (k if sign > 0 else 4 - k)) * d])
        c.ax.add_patch(FancyArrowPatch(path=Path([tuple(p0), tuple(ctrl), tuple(p2)],
                                                 [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                       arrowstyle="-|>", mutation_scale=10 + 24 * a, lw=1 + 12 * a,
                                       color=tint(PLUM, 0.5), zorder=4))
        if labels:
            u = 0.34
            pt = (1 - u) ** 2 * p0 + 2 * u * (1 - u) * ctrl + u ** 2 * p2
            c.text(pt[0], pt[1], rf"$\alpha_{{{t + 1}{k + 1}}} = {a:.2f}$", fs=15, color=PLUM, z=11,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))


def frame(n):
    c = Canvas(W_, H_ + TOP)
    c.ax.set_ylim(H_, -TOP)
    c.fig.canvas.draw()
    for k, y in enumerate(YH):
        strip(c, m.XC, y, HK[k], S=S)
        c.text(m.XC - 2 * S - 12, y, rf"$h_{k + 1}$", fs=19, ha="right", color=INK)
    c.ax.add_patch(FancyBboxPatch((m.XC - 2 * S - 8, YH[0] - S / 2 - 8), 4 * S + 16, YH[-1] - YH[0] + S + 16,
                                  boxstyle="round,pad=0,rounding_size=10", fc="none", ec=RING, lw=4, zorder=9))
    c.text(m.XC, YH[0] - S / 2 - 40, r"$\mathrm{all\ kept}$", fs=22, color=PLUM, z=10)
    for t in range(m.N):
        x = XS[t]
        strip(c, x, m.YS, Q[t] / np.abs(Q).max())            # the position's own vector: no chain between them
        c.text(x, m.Y_IN, tok(m.INS[t]), fs=24, color=INK)
        arr(c, (x, m.Y_IN - 30), (x, m.YS + SC / 2 + 6), BLUE)
        arr(c, (x, m.YS - SC / 2 - 6), (x, m.Y_OUT + 30), OCHRE)
        c.text(x, m.Y_OUT, tok(s2s.TGT[t]), fs=24, color=INK)
        if n == 2 or t == 0:
            xc, yc, s = x + 92, m.Y_IN - 105, SC * 0.6
            cstrip(c, xc, yc, CT[t], s)
            c.ax.add_patch(FancyBboxPatch((xc - 2 * s - 6, yc - s / 2 - 6), 4 * s + 12, s + 12,
                                          boxstyle="round,pad=0,rounding_size=6", fc="none", ec=RING,
                                          lw=3.2, zorder=9))
            c.text(xc + 52, yc, rf"$c_{t + 1}$", fs=20, color=PLUM, ha="left")
            arr(c, (xc - 20, yc - s / 2 - 8), (x + 2 * SC - 14, m.YS + SC / 2 + 6), PLUM, lw=2.6, head=18)
    if n == 1:
        curves(c, 0, True)
    else:
        for t in range(m.N):
            curves(c, t, False)
        c.text((XS[0] + XS[-1]) / 2, (m.Y_OUT + m.YS) / 2 - 10, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=40,
               color=PLUM, z=12, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    c.text((XS[0] + XS[-1]) / 2, H_ - 34, r"$\mathrm{each\ position\ its\ own}\ c_t = \alpha_{t1} h_1 + \cdots"
           r" + \alpha_{t5} h_5$", fs=22, color=PLUM)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for n in (1, 2):
        cv = frame(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    frame(2).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[3000, 5000], loop=0, optimize=True)
    print(np.round(np.array(A), 2).tolist())
