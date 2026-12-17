"""S5: backprop through time on the unrolled RNN (same layout and colours as the unrolled RNN figure), T = 5.
Frames on one canvas (d2-s5-bptt-1..13.png) and the GIF d2-s5-bptt.gif; d2-s5-bptt.png is the last frame.
   1      the inputs x_1..x_5 and h_0; the rest of the graph is a grey ghost
   2-6    forward pass: h_t (and y_hat_t) fill in left to right
   7      a loss L_t on every output, summed into L
   8-12   backward from the LAST loss L_5: the gradient walks back one step per frame along a strip under the
          graph, multiplied by the same factor (0.6) at every step back: 1, 0.6, 0.36, 0.22, 0.13.
          The arrow gets thinner and paler with the running product.
   13     every loss sends gradient back; W_hh was used at all 5 steps, so its gradient is a sum of 5 terms.
Colours: W_xh blue, W_hh terracotta (the recurrence, and the gradient flowing back along it), W_hy ochre, red = tanh.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, EDGE, ARROW, INK, tint

T = 5
FACTOR = 0.6                                   # the per-step factor of the story (one number, every step)
G = FACTOR ** np.arange(T)                     # gradient of L_5 reaching h_5, h_4, ..., h_1
W_, H_ = 2000, 1290
H0X, XS = 130, [430, 770, 1110, 1450, 1790]
Y_TOT, Y_L, Y_Y, Y_H, Y_X, Y_B, Y_S = 72, 222, 400, 625, 860, 1030, 1190
R, RX, RH0, RL, RB = 56, 46, 44, 44, 46
GH = "#d4d4d4"                                 # ghost: not computed yet
DIM = 0.38                                     # how far the forward graph fades during the backward pass
kw = dict(lw=5.0, head=30)


def col(c, on, dim):
    return GH if not on else (tint(c, DIM) if dim else c)


def loss_box(c, x, y, label, ec=EDGE, lw=4.0, fs=30):
    c.ax.add_patch(FancyBboxPatch((x - RL, y - RL), 2 * RL, 2 * RL, boxstyle="round,pad=0,rounding_size=14",
                                  fc="white", ec=ec, lw=lw, zorder=3))
    c.text(x, y, label, fs=fs, color=ec, z=6)


def frame(fwd, losses=False, back=0, final=False):
    """fwd: how many states are computed; back: how many states the L_5 gradient has reached (0..5)."""
    c = Canvas(W_, H_)
    dim = back > 0 or final
    stage = (r"forward\ pass" if not losses else r"a\ loss\ at\ every\ step" if not dim
             else r"backward\ from\ }\mathcal{L}_5\mathrm{" if not final else r"one\ }W_{hh}\mathrm{\ used\ 5\ times")
    c.text(40, 60, rf"$\mathrm{{{stage}}}$", fs=26, color=MUTED, ha="left")
    reached = {T - 1 - i: G[i] for i in range(back)}       # state index -> gradient of L_5 there

    # ---- forward graph
    c.node((H0X, Y_H), RH0, label=r"$h_0$", fs=26, lw=4, ec=tint(EDGE, DIM) if dim else EDGE,
           label_color=tint(INK, DIM) if dim else INK)
    for t, x in enumerate(XS):
        on = t < fwd
        prev = H0X if t == 0 else XS[t - 1]
        rp = RH0 if t == 0 else R
        walked = t - 1 in reached and t in reached           # the gradient has walked back along this step
        ccol = tint(TERRA, 0.22 + 0.78 * reached[t - 1]) if walked else col(TERRA, on, dim and not final)
        c.arrow((prev, Y_H), (x, Y_H), rp, R, color=ccol, **kw)
        c.arrow((x, Y_X), (x, Y_H), RX, R, color=col(BLUE, on, dim), **kw)
        c.arrow((x, Y_H), (x, Y_Y), R, R, color=col(OCHRE, on, dim), **kw)
        c.text((prev + x) / 2 + (12 if t == 0 else 0), Y_H - 44, r"$W_{hh}$", fs=24, color=ccol)
        ec = EDGE if on else GH
        if dim and (final or t != T - 1):
            ec = tint(EDGE, DIM)
        hk = EDGE if final else (tint(EDGE, DIM) if dim else EDGE)
        c.node((x, Y_X), RX, label=rf"$x_{{{t + 1}}}$", fs=28, ec=tint(EDGE, DIM) if dim else EDGE,
               label_color=tint(INK, DIM) if dim else INK)
        if on:
            c.node((x, Y_H), R, icon="sigmoid", icon_color=ACT if hk == EDGE else tint(ACT, DIM), ec=hk)
            c.node((x, Y_Y), R, label=rf"$\hat{{y}}_{{{t + 1}}}$", fs=28, ec=ec,
                   label_color=INK if ec == EDGE else ec)
        else:
            c.node((x, Y_H), R, ec=GH)
            c.node((x, Y_Y), R, ec=GH)
        c.text(x + 92, Y_H + 64, rf"$h_{{{t + 1}}}$", fs=26, color=(INK if hk == EDGE else tint(INK, DIM)) if on else GH)
    c.text(XS[0] - 64, (Y_X + Y_H) / 2, r"$W_{xh}$", fs=24, color=col(BLUE, fwd > 0, dim), ha="right")
    c.text(XS[0] - 64, (Y_H + Y_Y) / 2, r"$W_{hy}$", fs=24, color=col(OCHRE, fwd > 0, dim), ha="right")

    # ---- losses
    if losses:
        cx = (XS[0] + XS[-1]) / 2
        for t, x in enumerate(XS):
            hot = final or not dim or t == T - 1
            ec = EDGE if hot else tint(EDGE, DIM)
            if final:
                hot = False
            c.arrow((x, Y_Y), (x, Y_L), R, RL, color=ARROW if hot else tint(ARROW, DIM), lw=3.4, head=24,
                    ls=(0, (5, 4)))
            loss_box(c, x, Y_L, rf"$\mathcal{{L}}_{{{t + 1}}}$", ec=ec)
            c.ax.plot([x, cx + (t - 2) * 16], [Y_L - RL, Y_TOT + RL], color=tint(ARROW, 0.6), lw=2.4, zorder=1,
                      solid_capstyle="round")
        loss_box(c, cx, Y_TOT, r"$\mathcal{L}$", ec=EDGE if not dim or final else tint(EDGE, DIM))
        c.text(cx + RL + 18, Y_TOT, r"$= \mathcal{L}_1 + \mathcal{L}_2 + \cdots + \mathcal{L}_5$", fs=26,
               color=INK if not dim or final else tint(INK, DIM), ha="left")

    # ---- backward strip (one node per step, under its column)
    if back:
        c.text(H0X, Y_B, r"$\dfrac{\partial \mathcal{L}_5}{\partial h_t}$", fs=26, color=INK)
        for i in range(back):                  # i = 0 is h_5, i = 4 is h_1
            t = T - 1 - i
            g = G[i]
            ink = tint(TERRA, 0.22 + 0.78 * g)
            if i > 0:
                c.arrow((XS[t + 1], Y_B), (XS[t], Y_B), RB, RB, color=ink, lw=1.6 + 9 * g, head=16 + 18 * g)
                c.text((XS[t] + XS[t + 1]) / 2, Y_B - 42, rf"$\times {FACTOR:g}$", fs=22, color=MUTED)
            c.ax.add_patch(Circle((XS[t], Y_B), RB, fc=tint(TERRA, 0.08 + 0.5 * g), ec=ink, lw=2 + 3 * g, zorder=3))
            c.text(XS[t], Y_B, f"${round(g, 2):g}$", fs=24, color=INK)
            c.ax.add_patch(Circle((XS[t], Y_H), R + 14, fc="none", ec=ink, lw=1.5 + 5 * g, zorder=4))
        loss_box(c, XS[-1], Y_L, r"$\mathcal{L}_5$", ec=TERRA, lw=5.0)

    # ---- final: all losses, every use of W_hh, summed
    if final:
        c.text(H0X, Y_B, r"$\dfrac{\partial \mathcal{L}}{\partial h_t}$", fs=26, color=INK)
        for t, x in enumerate(XS):
            if t < T - 1:
                c.arrow((XS[t + 1], Y_B), (x, Y_B), RB, RB, color=TERRA, lw=5.0, head=28)
            c.ax.add_patch(Circle((x, Y_B), RB, fc=tint(TERRA, 0.45), ec=TERRA, lw=4.0, zorder=3))
            mid = ((H0X if t == 0 else XS[t - 1]) + x) / 2 + (12 if t == 0 else 0)
            c.ax.add_patch(Ellipse((mid, Y_H - 44), 126, 74, fc="none", ec=TERRA, lw=3.0, zorder=4))
        # the sum: one term per use of W_hh, each computed from the gradient at its own step
        c.text(H0X + 10, Y_S, r"$\dfrac{\partial \mathcal{L}}{\partial W_{hh}} =$", fs=26)
        for t, x in enumerate(XS):
            c.ax.plot([x, x], [Y_B + RB + 6, Y_S - 34], color=TERRA, lw=2.6, ls=(0, (2, 3)), zorder=2,
                      dash_capstyle="round")
            c.ax.add_patch(Circle((x, Y_S), 26, fc=TERRA, ec="none", zorder=4))
            c.text(x, Y_S, rf"${t + 1}$", fs=20, color="white")
            if t < T - 1:
                c.text((x + XS[t + 1]) / 2, Y_S, r"$+$", fs=32)
    return c


frames = []
states = ([dict(fwd=0)] + [dict(fwd=k) for k in range(1, T + 1)] + [dict(fwd=T, losses=True)]
          + [dict(fwd=T, losses=True, back=k) for k in range(1, T + 1)] + [dict(fwd=T, losses=True, final=True)])
for i, st in enumerate(states, 1):
    stem = f"d2-s5-bptt-{i}"
    frame(**st).save(stem, OUT)
    frames.append(os.path.join(OUT, stem + ".png"))
frame(**states[-1]).save("d2-s5-bptt", OUT)

ims = [Image.open(p).convert("RGB") for p in frames]
ims = [im.resize((1500, round(1500 * im.height / im.width)), Image.LANCZOS) for im in ims]
dur = [1600] + [900] * T + [1800] + [1500] + [1300] * (T - 1) + [4500]
ims[0].save(os.path.join(OUT, "d2-s5-bptt.gif"), save_all=True, append_images=ims[1:], duration=dur, loop=0,
            optimize=True)
print("wrote", len(frames), "frames")
