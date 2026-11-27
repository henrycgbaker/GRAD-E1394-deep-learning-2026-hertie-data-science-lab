"""S7 Limit #2 (Henry, 2026-11-26): the 'fan' of d2-s7-attention-all-at-once, flipped to read bottom-to-top like the
RNN figures it replaces (d2-s5-attention-context*): source words at the bottom, BLUE arrows up into the five kept
encoder vectors h_1..h_5 (greyscale columns); the plum fan rises from every h_k to every output position's c_t (width
~ alpha_tk); an OCHRE arrow from each c_t up to its output word on top. Same numbers as v7 / the fan (imported).
Frame 1: the first position only, its five lines labelled alpha_1k. Frame 2: all six at once, '... all at once!'.
Writes d2-s7-attention-all-at-once-v2-1..2.png, -v2.gif, -v2.png (= 2)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, PLUM, INK, BLUE, OCHRE

spec = importlib.util.spec_from_file_location("aao", os.path.join(HERE, "d2-s7-attention-all-at-once.py"))
aao = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aao)
A, HK, TGT, tok, shade, label, LINE, png = aao.A, aao.HK, aao.TGT, aao.tok, aao.shade, aao.label, aao.LINE, aao.png
SRC = aao.v7.s2s.SRC
NT, NK = A.shape
NAME = "d2-s7-attention-all-at-once-v2"


def arrow(c, p, q, col):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=0.9,head_width=0.5", mutation_scale=22,
                                   lw=4, color=col, zorder=5, shrinkA=0, shrinkB=0))


def fan_up(n):
    c = Canvas(2600, 1060)
    S = 46
    XI = np.linspace(700, 1900, NK)
    XO = np.linspace(380, 2220, NT)
    YW, YC_, YH, YS = 90, 260, 700, 960          # output words, c_t, centre of the h columns, source words
    top_h = YH - 2 * S
    show = range(NT) if n == 2 else [0]
    for t in show:
        for k in range(NK):
            c.ax.plot([XI[k], XO[t]], [top_h - 8, YC_ + 34], color=LINE, lw=1 + 12 * A[t, k], zorder=1,
                      solid_capstyle="round")
    if n == 1:
        for k in range(NK):
            label(c, (XI[k], top_h - 8), (XO[0], YC_ + 34), 0.22, rf"$\alpha_{{1{k + 1}}} = {A[0, k]:.2f}$")
    for k in range(NK):                          # source word -> h_k (blue), h_k a column of 4 cells
        c.text(XI[k], YS, tok(SRC[k]), fs=24, color=INK)
        arrow(c, (XI[k], YS - 30), (XI[k], YH + 2 * S + 6), BLUE)
        for j in range(4):
            c.ax.add_patch(Rectangle((XI[k] - S / 2, YH - 2 * S + j * S), S, S, fc=shade(HK[k, j]), ec="white",
                                     lw=1.5, zorder=3))
        c.text(XI[k] - S / 2 - 16, YH, rf"$h_{k + 1}$", fs=24, color=INK, ha="right")
    c.text(XI[-1] + 110, YH, r"$\mathrm{all\ kept}$", fs=24, color=PLUM, ha="left")
    for t in range(NT):                          # c_t -> output word (ochre)
        on = t in show
        c.text(XO[t], YC_, rf"$c_{t + 1}$", fs=24, color=PLUM if on else "#d0d0d0", z=6)
        if on:
            arrow(c, (XO[t], YC_ - 28), (XO[t], YW + 34), OCHRE)
        c.ax.add_patch(FancyBboxPatch((XO[t] - 110, YW - 32), 220, 64, boxstyle="round,pad=0,rounding_size=14",
                                      fc="white", ec=INK if on else "#cfcfcf", lw=3.6, zorder=3))
        c.text(XO[t], YW, tok(TGT[t]), fs=24, z=6, color=INK if on else "#c8c8c8")
    if n == 2:
        c.text((XO[0] + XO[-1]) / 2, (YC_ + top_h) / 2 + 10, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=40, color=PLUM,
               z=13, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    return c


if __name__ == "__main__":
    frames = []
    for n in (1, 2):
        cv = fan_up(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    fan_up(2).save(NAME, OUT)
    q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[3000, 5000], loop=0, optimize=True)
