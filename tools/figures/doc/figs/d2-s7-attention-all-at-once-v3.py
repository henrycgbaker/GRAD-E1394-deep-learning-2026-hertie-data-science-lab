"""S7 Limit #2 (Henry, 2026-11-26): v9 (d2-s7-attention-all-at-once-v2, cross-attention read bottom-to-top) with the
decoder's own inputs made visible: each output position t is driven by its input word (<bos>, das, Gericht, ...),
which makes its query q_t -- a BLUE arrow from that word into c_t -- so it is clear why c_1 and c_2 look in different
places. No '... all at once!' here (parallelism is Limit #3's point; see d2-s7-self-attention-same-level).
Frame 1: c_1 only, its five alphas labelled. Frame 2: every c_t, each its own blend of the five kept vectors.
Writes d2-s7-attention-all-at-once-v3-1..2.png, -v3.gif, -v3.png (= 2)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, PLUM, INK, BLUE, OCHRE

spec = importlib.util.spec_from_file_location("v2", os.path.join(HERE, "d2-s7-attention-all-at-once-v2.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
A, HK, TGT, tok, shade, label, LINE, png, arrow, SRC = v2.A, v2.HK, v2.TGT, v2.tok, v2.shade, v2.label, v2.LINE, \
    v2.png, v2.arrow, v2.SRC
INS = v2.aao.INS
NT, NK = A.shape
NAME = "d2-s7-attention-all-at-once-v3"


def fig(n):
    c = Canvas(2600, 1060)
    S = 46
    XI = np.linspace(700, 1900, NK)
    XO = np.linspace(420, 2260, NT)
    YW, YC_, YH, YS = 90, 260, 700, 960
    top_h = YH - 2 * S
    show = range(NT) if n == 2 else [0]
    for t in show:
        for k in range(NK):
            c.ax.plot([XI[k], XO[t]], [top_h - 8, YC_ + 34], color=LINE, lw=1 + 12 * A[t, k], zorder=1,
                      solid_capstyle="round")
    if n == 1:
        for k in range(NK):
            label(c, (XI[k], top_h - 8), (XO[0], YC_ + 34), 0.22, rf"$\alpha_{{1{k + 1}}} = {A[0, k]:.2f}$")
    for k in range(NK):
        c.text(XI[k], YS, tok(SRC[k]), fs=24, color=INK)
        arrow(c, (XI[k], YS - 30), (XI[k], YH + 2 * S + 6), BLUE)
        for j in range(4):
            c.ax.add_patch(Rectangle((XI[k] - S / 2, YH - 2 * S + j * S), S, S, fc=shade(HK[k, j]), ec="white",
                                     lw=1.5, zorder=3))
        c.text(XI[k] - S / 2 - 16, YH, rf"$h_{k + 1}$", fs=24, color=INK, ha="right")
    c.text(XI[-1] + 110, YH, r"$\mathrm{all\ kept}$", fs=24, color=PLUM, ha="left")
    for t in range(NT):
        on = t in show
        c.text(XO[t], YC_, rf"$c_{t + 1}$", fs=24, color=PLUM if on else "#d0d0d0", z=6)
        c.text(XO[t] - 98, YC_, tok(INS[t]), fs=20, color=INK if on else "#c8c8c8", z=6, ha="right")   # decoder input -> query
        if on:
            arrow(c, (XO[t] - 88, YC_), (XO[t] - 30, YC_), BLUE)
            arrow(c, (XO[t], YC_ - 28), (XO[t], YW + 34), OCHRE)
        c.ax.add_patch(FancyBboxPatch((XO[t] - 110, YW - 32), 220, 64, boxstyle="round,pad=0,rounding_size=14",
                                      fc="white", ec=INK if on else "#cfcfcf", lw=3.6, zorder=3))
        c.text(XO[t], YW, tok(TGT[t]), fs=24, z=6, color=INK if on else "#c8c8c8")
    return c


if __name__ == "__main__":
    frames = []
    for n in (1, 2):
        cv = fig(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    fig(2).save(NAME, OUT)
    q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[3000, 5000], loop=0, optimize=True)
