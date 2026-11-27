"""S7 Limit #2 (Henry, 2026-11-26): two restyles of d2-s5-attention-context-v7 (the transformer picture: every output
position mixes ALL the kept encoder vectors h_1..h_5, alpha_t = softmax(q_t . h_k), all positions at once), in the
styles of two existing S6/S7 figures. Same numbers as v7 (imported).
  ticks: the 'all ten at tick 1' style (d2-s6-three-limits row 3): six round units in a row (one per output position,
         plum ring), the five encoder vectors as nodes below, a line from every h_k into every unit, width ~ alpha.
  fan:   the 'every vector kept' style (d2-s6-three-limits row 2): the five encoder vectors as a strip on top, the six
         output words in boxes below, a fan of lines from every vector to every word, width ~ alpha.
Each in 2 frames: 1 = the first position only, its five lines labelled alpha_1k; 2 = all six at once, '... all at once!'.
Writes d2-s7-attention-all-at-once-{ticks,fan}-1..2.png, .gif, .png (= 2)."""
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, PLUM, INK, ACT, tint

spec = importlib.util.spec_from_file_location("v7", os.path.join(HERE, "d2-s5-attention-context-v7.py"))
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)
A, HK, INS, TGT, tok = np.array(v7.A), v7.HK, v7.m.INS, v7.s2s.TGT, v7.tok
NT, NK = A.shape
NAME = "d2-s7-attention-all-at-once"
LINE = tint(PLUM, 0.55)


def shade(v):
    g = 0.94 - 0.62 * (np.clip(v, -1, 1) + 1) / 2
    return (g, g, g)


def label(c, p, q, u, text, fs=17):
    pt = (1 - u) * np.array(p) + u * np.array(q)
    c.text(pt[0], pt[1], text, fs=fs, color=PLUM, z=12, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))


def ticks(n):
    W_, H_ = 2600, 760
    c = Canvas(W_, H_)
    XO = np.linspace(560, 2420, NT)               # output units
    XI = np.linspace(560 + 186, 2420 - 186, NK)   # encoder vectors below
    YO, YI, R = 250, 600, 62
    c.text(200, YO, r"$\mathrm{output}$" + "\n" + r"$\mathrm{positions}$", fs=24, color=INK, ha="center")
    c.text(200, YI, r"$\mathrm{encoder}\ h_k$" + "\n" + r"$\mathrm{(all\ kept)}$", fs=24, color=PLUM, ha="center")
    show = range(NT) if n == 2 else [0]
    for t in show:
        for k in range(NK):
            a = A[t, k]
            c.ax.plot([XI[k], XO[t]], [YI - R, YO + R], color=LINE, lw=1 + 12 * a, zorder=1,
                      solid_capstyle="round")
    if n == 1:
        for k in range(NK):
            label(c, (XI[k], YI - R), (XO[0], YO + R), 0.35, rf"$\alpha_{{1{k + 1}}} = {A[0, k]:.2f}$")
    for t in range(NT):
        on = t in show
        c.node((XO[t], YO), R, icon="tanh" if on else None, icon_color=ACT, lw=4.2,
               ec=INK if on else "#cfcfcf")
        if on:
            c.ax.add_patch(Circle((XO[t], YO), R + 12, fc="none", ec=PLUM, lw=5, zorder=4))
        c.text(XO[t], YO - R - 50, tok(TGT[t]), fs=24, color=INK if on else "#c8c8c8")
        c.text(XO[t] + R + 8, YO + R + 6, rf"$c_{t + 1}$", fs=20, color=PLUM if on else "#d0d0d0", ha="left")
    for k in range(NK):
        c.node((XI[k], YI), R * 0.75, label=rf"$h_{k + 1}$", fs=26, lw=4.2)
    if n == 2:
        c.text((XO[0] + XO[-1]) / 2, (YO + YI) / 2, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=40, color=PLUM, z=13,
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    return c


def fan(n):
    W_, H_ = 2600, 760
    c = Canvas(W_, H_)
    S = 46
    XI = np.linspace(700, 1900, NK)
    YI, YO = 170, 600
    XO = np.linspace(380, 2220, NT)
    show = range(NT) if n == 2 else [0]
    for t in show:
        for k in range(NK):
            a = A[t, k]
            c.ax.plot([XI[k], XO[t]], [YI + 2 * S + 8, YO - 34], color=LINE, lw=1 + 12 * a, zorder=1)
    if n == 1:
        for k in range(NK):
            label(c, (XI[k], YI + 2 * S + 8), (XO[0], YO - 34), 0.15 + 0.13 * k, rf"$\alpha_{{1{k + 1}}} = {A[0, k]:.2f}$")
    for k in range(NK):                            # each encoder vector, a column of 4 cells (as the figure's strip)
        for j in range(4):
            c.ax.add_patch(Rectangle((XI[k] - S / 2, YI - 2 * S + j * S), S, S, fc=shade(HK[k, j]), ec="white",
                                     lw=1.5, zorder=3))
        c.text(XI[k], YI - 2 * S - 34, rf"$h_{k + 1}$", fs=24, color=INK)
    c.text(XI[-1] + 120, YI, r"$\mathrm{all\ kept}$", fs=24, color=PLUM, ha="left")
    for t in range(NT):
        on = t in show
        c.ax.add_patch(FancyBboxPatch((XO[t] - 110, YO - 32), 220, 64, boxstyle="round,pad=0,rounding_size=14",
                                      fc="white", ec=INK if on else "#cfcfcf", lw=3.6, zorder=3))
        c.text(XO[t], YO, tok(TGT[t]), fs=24, z=6, color=INK if on else "#c8c8c8")
        c.text(XO[t], YO + 62, rf"$c_{t + 1}$", fs=20, color=PLUM if on else "#d0d0d0")
    if n == 2:
        c.text((XO[0] + XO[-1]) / 2, (YI + YO) / 2 + 40, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=40, color=PLUM,
               z=13, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    for key, f in (("ticks", ticks), ("fan", fan)):
        frames = []
        for n in (1, 2):
            cv = f(n)
            cv.fig.savefig(f"{OUT}/{NAME}-{key}-{n}.png", dpi=250, facecolor="white")
            frames.append(png(cv))
        f(2).save(f"{NAME}-{key}", OUT)
        q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
        q[0].save(f"{OUT}/{NAME}-{key}.gif", save_all=True, append_images=q[1:], duration=[3000, 5000], loop=0,
                  optimize=True)
