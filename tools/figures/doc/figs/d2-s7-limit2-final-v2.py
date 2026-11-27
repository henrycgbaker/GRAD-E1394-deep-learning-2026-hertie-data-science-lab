"""S7 Limit #2, FINAL attention figure (Fable pass, 2026-11-26): the fix for 'one fixed summary', drawn as the
counterpart of d2-s5-static-context-v2 (the same decoder, red c boxes -> plum c_t boxes).

Bottom to top, as the RNN figures: source words -> (blue) -> the five encoder vectors h_1..h_5, ALL KEPT (greyscale
columns). Above them the decoder chain s_0 -> s_1 -> ... -> s_6 (terracotta) with an ochre arrow from each s_t up to
its output word. Under every s_t sits that step's own context c_t (greyscale strip, plum ring):
    q_t   the query, a plum arrow from the previous decoder state s_{t-1} into c_t ("what do I need next?")
    fan   a plum line from every h_j up to c_t, width ~ alpha_tj = softmax_j(q_t . k_j)
    c_t = sum_j alpha_tj v_j rises into s_t (plum arrow), which emits the word.
No decoder input words (the fed-back previous word is not this slide's point; it is in d2-s5-static-context) and no
'all at once' (parallelism is Limit #3: d2-s7-self-attention-same-level).

The weights alpha are HAND-SPECIFIED, in the shape of a trained translation model's alignment (das->the,
Gericht->court, hob->overturned, das->the, Verbot->ban, auf->overturned); each row sums to 1. (The earlier versions'
weights came from random untrained vectors and aligned nothing.) The h_j shades are the computed encoder states of
d2-s5-seq2seq-run; c_t = alpha_t @ H is computed from them, shaded on its own scale; s_t shades as in that figure.

v2 (Henry, 2026-11-26): adds frame 4, '... all at once!': the terracotta recurrence s_{t-1} -> s_t drops away
(training with the whole target known: the transformer), so nothing waits for the previous step and every c_t is
formed at once. Imports v1 unchanged. Writes d2-s7-limit2-final-v2-1..4.png, -v2.gif, -v2.png (= 4).
v1 frames: 1 step 1 only (alpha_1j labelled); 2 step 2 only, step 1's c_1 kept (alpha_2j labelled: a different blend);
3 every step with its own fan. Writes d2-s7-limit2-final-1..3.png, .gif, .png/.svg (= frame 3)."""
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, PLUM, INK, tint

spec = importlib.util.spec_from_file_location("s2s", os.path.join(HERE, "d2-s5-seq2seq-run.py"))
s2s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2s)                    # only computes; its drawing runs under __main__
tok, SRC, TGT = s2s.tok, s2s.SRC, s2s.TGT

NAME = "d2-s7-limit2-final-v2"
HK = np.array(s2s.H[1:])                        # encoder states h_1..h_5 (computed)
A = np.array([
    # the  court overt. the   ban
    [.72, .10, .05, .09, .04],                  # das
    [.12, .74, .07, .03, .04],                  # Gericht
    [.03, .10, .70, .04, .13],                  # hob
    [.08, .03, .07, .66, .16],                  # das
    [.02, .04, .08, .14, .72],                  # Verbot
    [.02, .05, .71, .05, .17],                  # auf
])
assert np.allclose(A.sum(1), 1)
NT, NK = A.shape
CT = A @ HK
CSCALE = np.abs(CT).max()

W_, H_ = 2600, 1330
XO = np.linspace(640, 2400, NT)                 # decoder steps
X0 = XO[0] - (XO[1] - XO[0])                    # s_0
XI = np.linspace(800, 2240, NK)                 # encoder vectors
Y_OUT, YS, YC, YH, Y_SRC = 80, 300, 520, 1010, 1265
SS, SCT, SH = 34, 34, 46                        # cell sizes: s_t, c_t, h_j
LINE = tint(PLUM, 0.55)
FAINT = "#d2d2d2"


def shade(v):
    g = 0.94 - 0.62 * (np.clip(v, -1, 1) + 1) / 2
    return (g, g, g)


def hstrip(c, x, y, vals, S, on=True):
    x0 = x - 2 * S
    for j, v in enumerate(vals):
        fc = shade(v)
        if not on:
            fc = tuple(1 - 0.3 * (1 - np.array(fc)))
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=fc, ec="#9a9a9a" if on else "#dcdcdc", lw=1.6,
                                 zorder=3))


def arr(c, p, q, color, lw=4.2, head=24, z=2):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))


def lab(c, x, y, s, fs=20, color=PLUM, **kw):
    c.text(x, y, s, fs=fs, color=color, z=12, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), **kw)


def frame(n):
    c = Canvas(W_, H_)
    top_h = YH - 2 * SH
    apex_y = YC + SCT / 2 + 14
    fans = {1: [0], 2: [1], 3: range(NT), 4: range(NT)}[n]        # steps whose fan is drawn
    shown = {1: [0], 2: [0, 1], 3: range(NT), 4: range(NT)}[n]    # steps already decoded (c_t, s_t, word in full ink)
    focus = fans[0] if n < 3 else None
    par = n == 4                                   # no recurrence: all at once

    # ---- encoder: source words -> h_j, all kept
    for k in range(NK):
        c.text(XI[k], Y_SRC, tok(SRC[k]), fs=26, color=INK)
        arr(c, (XI[k], Y_SRC - 34), (XI[k], YH + 2 * SH + 8), BLUE)
        for j in range(4):
            c.ax.add_patch(Rectangle((XI[k] - SH / 2, top_h + j * SH), SH, SH, fc=shade(HK[k, j]), ec="#9a9a9a",
                                     lw=1.6, zorder=3))
        c.text(XI[k] - SH / 2 - 18, YH, rf"$h_{k + 1}$", fs=26, color=INK, ha="right")
    c.text(XI[-1] + 90, YH, r"$\mathrm{all\ kept}$", fs=26, color=PLUM, ha="left")

    # ---- the fans: every h_j -> c_t, width ~ alpha_tj
    for t in fans:
        for k in range(NK):
            a = A[t, k]
            col = LINE if (n < 3 or a >= 0.3) else tint(PLUM, 0.3)
            c.ax.plot([XI[k], XO[t]], [top_h - 10, apex_y], color=col, lw=1.2 + 15 * a, zorder=1,
                      solid_capstyle="round")
    if focus is not None:
        yl = top_h - 105
        u = (top_h - 10 - yl) / (top_h - 10 - apex_y)
        for k in range(NK):
            x = XI[k] + u * (XO[focus] - XI[k])
            lab(c, x, yl, rf"$\alpha_{{{focus + 1}{k + 1}}} = {A[focus, k]:.2f}$")

    # ---- decoder: s_0 -> s_1 -> ... ; under each s_t its own c_t; above it its word
    hstrip(c, X0, YS, s2s.S_[0], SS)
    c.text(X0 - 2 * SS - 14, YS - 46, r"$s_0$", fs=26, ha="left", color=INK)
    for t in range(NT):
        x, on = XO[t], t in shown
        xp = X0 if t == 0 else XO[t - 1]
        ink = INK if on else "#c8c8c8"
        if not par:
            arr(c, (xp + 2 * SS + 8, YS), (x - 2 * SS - 8, YS), TERRA if on else tint(TERRA, 0.3))
        hstrip(c, x, YS, s2s.S_[t + 1], SS, on)
        c.text(x - 2 * SS - 14, YS - 46, rf"$s_{t + 1}$", fs=26, ha="left", color=ink)
        arr(c, (x, YS - SS / 2 - 8), (x, Y_OUT + 36), OCHRE if on else tint(OCHRE, 0.3))
        c.text(x, Y_OUT, tok(TGT[t]), fs=26, color=ink)
        if not on:
            c.text(x, YC, rf"$c_{t + 1}$", fs=24, color=FAINT)
            continue
        # c_t: greyscale data strip, plum ring (the counterpart of the red box round c)
        for j, v in enumerate(CT[t]):
            c.ax.add_patch(Rectangle((x - 2 * SCT + j * SCT, YC - SCT / 2), SCT, SCT, fc=shade(v / CSCALE),
                                     ec="#9a9a9a", lw=1.6, zorder=3))
        c.ax.add_patch(FancyBboxPatch((x - 2 * SCT - 9, YC - SCT / 2 - 9), 4 * SCT + 18, SCT + 18,
                                      boxstyle="round,pad=0,rounding_size=9", fc="none", ec=tint(PLUM, 0.8), lw=4.5,
                                      zorder=9))
        c.text(x + 2 * SCT + 24, YC, rf"$c_{t + 1}$", fs=26, color=PLUM, ha="left")
        arr(c, (x, YC - SCT / 2 - 12), (x, YS + SS / 2 + 8), PLUM, lw=3.6, head=22)
        # q_t: from the previous state into this step's attention
        live = n >= 3 or t == focus
        p, q = np.array([xp + 2 * SS - 14, YS + SS / 2 + 10]), np.array([x - 2 * SCT - 16, YC - 6])
        arr(c, tuple(p), tuple(q), PLUM if live else tint(PLUM, 0.35), lw=2.6, head=18)
        if live:
            m = 0.5 * (p + q)
            c.text(m[0] + 22, m[1] - 20, rf"$q_{t + 1}$", fs=24, color=PLUM, ha="left")
    if par:
        c.text((XO[0] + XO[-1]) / 2, (YC + top_h) / 2 + 20, r"$\ldots\ \mathrm{all\ at\ once!}$", fs=44, color=PLUM,
               z=13, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.88))
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for n in (1, 2, 3, 4):
        cv = frame(n)
        cv.fig.savefig(f"{OUT}/{NAME}-{n}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    frame(4).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[3000, 3000, 3000, 5000], loop=0,
              optimize=True)
    print(np.round(CT, 2))
