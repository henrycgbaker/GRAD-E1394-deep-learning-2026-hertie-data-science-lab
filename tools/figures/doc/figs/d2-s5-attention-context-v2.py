"""S7 Limit #2 (Henry, 2026-11-26): the attention counterpart of d2-s5-static-context-v2 ('fixed values').
Same decoder (imported from d2-s5-static-context / d2-s5-seq2seq-run, same states and words), but the encoder's
states h_1..h_5 are all kept (left, stacked) and each step gets its OWN context c_t beside its input, in plum:
c_t = sum_k a_tk h_k with a_t = softmax(s_{t-1} . h_k) (dot-product attention on the decoder's previous state),
so every c_t has different values.
v2 (Henry, 2026-11-26): faint plum arrows from every h_k into c_1, width proportional to its weight alpha_1k,
which is written beside it. Writes d2-s5-attention-context-v2.png/.svg."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyBboxPatch
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, PLUM, INK, MUTED, tint

spec = importlib.util.spec_from_file_location("sc", os.path.join(HERE, "d2-s5-static-context.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
s2s = m.s2s
strip, arr, tok, SC = m.strip, m.arr, m.tok, m.SC

NAME = "d2-s5-attention-context-v2"
HK = np.array(s2s.H[1:])                        # the five encoder states, all kept
A = []
for t in range(m.N):
    z = HK @ s2s.S_[t]                          # s_{t-1} . h_k
    a = np.exp(z - z.max()); A.append(a / a.sum())
CT = [a @ HK for a in A]                        # c_t: a different mix at every step
RING = tint(PLUM, 0.75)
SHIFT = 260                                     # v2: room for the alpha labels
m.XS = [x + SHIFT for x in m.XS]
m.W_ = m.W_ + SHIFT


def draw():
    c = Canvas(m.W_, m.H_)
    c.fig.canvas.draw()
    # encoder states, all kept
    S = SC * 0.9
    ys = [m.YS - 2 * 46 + 46 * k for k in range(5)]
    for k, y in enumerate(ys):
        strip(c, m.XC, y, HK[k], S=S)
        c.text(m.XC - 2 * S - 12, y, rf"$h_{k + 1}$", fs=19, ha="right", color=INK)
    c.ax.add_patch(FancyBboxPatch((m.XC - 2 * S - 8, ys[0] - S / 2 - 8), 4 * S + 16, ys[-1] - ys[0] + S + 16,
                                  boxstyle="round,pad=0,rounding_size=10", fc="none", ec=RING, lw=4, zorder=9))
    c.text(m.XC, ys[-1] + S / 2 + 42, r"$\mathrm{all\ kept}$", fs=22, color=PLUM, z=10)
    prev = m.XC + 2 * S + 170
    for t in range(m.N):
        x = m.XS[t]
        arr(c, (prev + 6, m.YS), (x - 2 * SC - 6, m.YS), m.DARK if t == 0 else TERRA)
        strip(c, x, m.YS, s2s.S_[t + 1])
        c.text(x - 2 * SC + 2, m.YS - 46, rf"$s_{t + 1}$", fs=24, ha="left", color=INK)
        c.text(x, m.Y_IN, tok(m.INS[t]), fs=24, color=INK)
        arr(c, (x, m.Y_IN - 30), (x, m.YS + SC / 2 + 6), BLUE)
        arr(c, (x, m.YS - SC / 2 - 6), (x, m.Y_OUT + 30), OCHRE)
        c.text(x, m.Y_OUT, tok(s2s.TGT[t]), fs=24, color=INK)
        # its own context c_t, in plum
        xc, yc, s = x + 92, m.Y_IN - 105, SC * 0.6
        strip(c, xc, yc, CT[t], S=s)
        c.ax.add_patch(FancyBboxPatch((xc - 2 * s - 6, yc - s / 2 - 6), 4 * s + 12, s + 12,
                                      boxstyle="round,pad=0,rounding_size=6", fc="none", ec=RING, lw=3.2, zorder=9))
        c.text(xc + 52, yc, rf"$c_{t + 1}$", fs=20, color=PLUM, ha="left")
        arr(c, (xc - 20, yc - s / 2 - 8), (x + 2 * SC - 14, m.YS + SC / 2 + 6), PLUM, lw=2.6, head=18)
        prev = x + 2 * SC
    # c_1 = sum_k alpha_1k h_k: one faint arrow per encoder state, width by weight
    from matplotlib.patches import FancyArrowPatch
    x1, y1 = m.XS[0] + 92 - 2 * SC * 0.6 - 8, m.Y_IN - 105
    for k, y in enumerate(ys):
        a = A[0][k]
        c.ax.add_patch(FancyArrowPatch((m.XC + 2 * S + 170, y), (x1, y1), arrowstyle="-|>", mutation_scale=12 + 30 * a,
                                       lw=1 + 14 * a, color=tint(PLUM, 0.45), shrinkA=0, shrinkB=0, zorder=2,
                                       connectionstyle="arc3,rad=-0.12"))
        c.text(m.XC + 2 * S + 18, y, rf"$\alpha_{{1{k + 1}}} = {a:.2f}$", fs=16, color=PLUM,
               ha="left", z=10)
    c.text((m.XS[0] + m.XS[-1]) / 2, m.Y_IN + 80, r"$\mathrm{each\ step\ its\ own}\ c_t\mathrm{:\ a\ new\ mix\ of\ all}\ h_k$", fs=22, color=PLUM)
    return c


if __name__ == "__main__":
    draw().save(NAME, OUT, png_dpi=250)
    print("attention weights per step:", np.round(np.array(A), 2).tolist())
