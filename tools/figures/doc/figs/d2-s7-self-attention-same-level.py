"""S7 Limit #3 (Henry, 2026-11-26): self-attention drawn 'on one level' -- one sequence, every token exchanging
information with every other, in the blue-in / ochre-out style of the RNN figures.
  bottom: the words, BLUE arrows up into their vectors x_t (greyscale columns, one row)
  plum arcs ABOVE that row join the tokens (width ~ alpha); an OCHRE arrow from each x_t up to its new vector z_t
  (z_t = sum_j alpha_tj v_j, greyscale column on top).
Frame 1: one token ('ban') gathers from all five (incl. itself, the small loop), alphas labelled; its z ringed.
Frame 2: every token at once, '... all at once!'.
alpha = softmax(q_t . k_j / sqrt(d)) with seeded random q, k, v (illustrative numbers, d = 4).
Writes d2-s7-self-attention-same-level-1..2.png, .gif, .png (= 2)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle, Arc
from matplotlib.path import Path
from PIL import Image
from d2_common import Canvas, OUT, PLUM, INK, BLUE, OCHRE

spec = importlib.util.spec_from_file_location("v2", os.path.join(HERE, "d2-s7-attention-all-at-once-v2.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
shade, label, LINE, png, arrow, tok, SRC = v2.shade, v2.label, v2.LINE, v2.png, v2.arrow, v2.tok, v2.SRC
NAME = "d2-s7-self-attention-same-level"
T, D, TGT_T = len(SRC), 4, 4

rng = np.random.default_rng(164)   # seed chosen so 'ban' draws mostly on 'court'
Xv = np.tanh(rng.normal(0, 0.9, (T, D)))
Q, K, V = (Xv @ rng.normal(0, 1.2, (D, D)) for _ in range(3))
Sc = Q @ K.T / np.sqrt(D)
A = np.exp(Sc - Sc.max(1, keepdims=True))
A /= A.sum(1, keepdims=True)
Z = np.tanh(A @ V)


def column(c, x, yc, vals, S=46):
    for j in range(4):
        c.ax.add_patch(Rectangle((x - S / 2, yc - 2 * S + j * S), S, S, fc=shade(vals[j]), ec="white", lw=1.5,
                                 zorder=3))


def arc(c, x0, x1, y, h, lw):
    p0, p2 = np.array([x0, y]), np.array([x1, y])
    ctrl = (p0 + p2) / 2 + np.array([0, -2 * h])
    c.ax.add_patch(FancyArrowPatch(path=Path([tuple(p0), tuple(ctrl), tuple(p2)], [Path.MOVETO, Path.CURVE3,
                                                                                  Path.CURVE3]),
                                   arrowstyle="-", lw=lw, color=LINE, zorder=1, capstyle="round"))
    return (p0 + p2) / 2 + np.array([0, -h])   # the arc's peak


def fig(n):
    c = Canvas(2800, 1160)
    S = 46
    XS = np.linspace(500, 2100, T)
    YZ, YX, YW = 140, 760, 1060
    top_x = YX - 2 * S - 8
    for t in range(T):
        on = n == 2 or t == TGT_T
        c.text(XS[t], YW, tok(SRC[t]), fs=24, color=INK)
        arrow(c, (XS[t], YW - 30), (XS[t], YX + 2 * S + 6), BLUE)
        column(c, XS[t], YX, Xv[t])
        c.text(XS[t] - S / 2 - 16, YX, rf"$x_{t + 1}$", fs=24, color=INK, ha="right")
        if on:
            arrow(c, (XS[t], top_x - 4), (XS[t], YZ + 2 * S + 10), OCHRE)
            column(c, XS[t], YZ, Z[t])
            c.text(XS[t] - S / 2 - 16, YZ, rf"$z_{t + 1}$", fs=24, color=INK, ha="right")
        else:
            c.ax.add_patch(Rectangle((XS[t] - S / 2, YZ - 2 * S), S, 4 * S, fc="none", ec="#dddddd", lw=2,
                                     ls=(0, (4, 3)), zorder=3))
    if n == 1:
        t = TGT_T
        for j in range(T):
            if j == t:
                continue
            pk = arc(c, XS[j] + 6, XS[t] - 6, top_x, 70 + 55 * abs(t - j), 1 + 14 * A[t, j])
            c.text(pk[0], pk[1] - 10, rf"$\alpha_{{{t + 1}{j + 1}}} = {A[t, j]:.2f}$", fs=17, color=PLUM, z=12,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        c.ax.add_patch(Arc((XS[t] + 40, top_x - 34), 70, 70, theta1=-120, theta2=200, lw=1 + 14 * A[t, t],
                           color=LINE, zorder=1))
        c.text(XS[t] + 140, top_x - 60, rf"$\alpha_{{{t + 1}{t + 1}}} = {A[t, t]:.2f}$", fs=17, color=PLUM,
               ha="left", z=12)
    else:
        for i in range(T):
            for j in range(i + 1, T):
                arc(c, XS[i], XS[j], top_x, 70 + 55 * (j - i), 1 + 7 * (A[i, j] + A[j, i]))
        c.text((XS[0] + XS[-1]) / 2, (YZ + top_x) / 2 + 40, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=40,
               color=PLUM, z=13, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    c.text(XS[-1] + 180, YX, r"$\mathrm{one\ sequence}$", fs=24, color=MUTED_, ha="left")
    return c


MUTED_ = "#8a8a8a"

if __name__ == "__main__":
    frames = []
    for n in (1, 2):
        cv = fig(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    fig(2).save(NAME, OUT)
    q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[3000, 5000], loop=0, optimize=True)
