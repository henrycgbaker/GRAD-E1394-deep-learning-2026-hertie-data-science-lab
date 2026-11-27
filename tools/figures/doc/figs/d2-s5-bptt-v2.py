"""v2 of d2-s5-bptt.py (S6 doc notes, 2026-11-26): the BPTT build re-cut to follow the slide's list, one loss at a time.
Same graph, layout and colours as d2-s5-bptt.py (T = 5, factor 0.6), on one taller canvas so a strip per loss fits
under the graph (the backward pass sits below the forward pass).
   1      forward pass done (= d2-s5-bptt-6)
   2      a loss at every step, L_1 .. L_5, NOT yet summed (no L box)
   3-7    backward from L_5 alone: dL_5/dh_t walks back one step per frame, x0.6 per step: 1, 0.6, 0.36, 0.22, 0.13
   8      then L_4: its own strip on the line below, in one frame (1, 0.6, 0.36, 0.22 under h_4 .. h_1)
   9      then L_3: its strip alone (S6 doc note, rev 12631: a separate frame for L_3)
   10     and so on: the strips of L_2 and L_1 join in one frame
   11     the losses summed, L = L_1 + ... + L_5; one W_hh used 5 times (every W_hh edge ringed),
          dL/dW_hh = a sum of five terms, one per step
Writes d2-s5-bptt-v2-1..11.png, d2-s5-bptt-v2.gif, d2-s5-bptt-v2.png (= frame 11).
The frame function is copied from d2-s5-bptt.py (that script builds its frames at import), then changed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, EDGE, ARROW, INK, tint

T = 5
FACTOR = 0.6
W_, H_ = 2000, 1560
H0X, XS = 130, [430, 770, 1110, 1450, 1790]
Y_TOT, Y_L, Y_Y, Y_H, Y_X = 72, 222, 400, 625, 860
Y_ROW0, DY_ROW, Y_S = 1000, 92, 1480           # strip of L_5 at Y_ROW0, then L_4, L_3, ... one row below the other
R, RX, RH0, RL, RB = 56, 46, 44, 44, 34
GH = "#d4d4d4"
DIM = 0.38
kw = dict(lw=5.0, head=30)


def col(c, on, dim):
    return GH if not on else (tint(c, DIM) if dim else c)


def loss_box(c, x, y, label, ec=EDGE, lw=4.0, fs=30):
    c.ax.add_patch(FancyBboxPatch((x - RL, y - RL), 2 * RL, 2 * RL, boxstyle="round,pad=0,rounding_size=14",
                                  fc="white", ec=ec, lw=lw, zorder=3))
    c.text(x, y, label, fs=fs, color=ec, z=6)


def strip(c, k, n, ring):
    """The gradient of L_k walking back, n states reached (n <= k). Row of L_5 on top, L_1 at the bottom."""
    y = Y_ROW0 + (T - k) * DY_ROW
    c.text(H0X, y, rf"$\partial \mathcal{{L}}_{k} / \partial h_t$", fs=22, color=INK)
    last = k - 1                                 # state index of h_k
    for i in range(n):
        t = last - i
        g = FACTOR ** i
        ink = tint(TERRA, 0.22 + 0.78 * g)
        if i > 0:
            c.arrow((XS[t + 1], y), (XS[t], y), RB, RB, color=ink, lw=1.4 + 7 * g, head=13 + 14 * g)
            if k == T:
                c.text((XS[t] + XS[t + 1]) / 2, y - 34, rf"$\times {FACTOR:g}$", fs=19, color=MUTED)
        c.ax.add_patch(Circle((XS[t], y), RB, fc=tint(TERRA, 0.08 + 0.5 * g), ec=ink, lw=2 + 2.5 * g, zorder=3))
        c.text(XS[t], y, f"${round(g, 2):g}$", fs=20, color=INK)
        if ring:
            c.ax.add_patch(Circle((XS[t], Y_H), R + 14, fc="none", ec=ink, lw=1.5 + 5 * g, zorder=4))


def frame(losses=False, rows=None, final=False):
    """rows: {k: states reached by the gradient of L_k}; the first key is the loss walking back now."""
    rows = rows or {}
    c = Canvas(W_, H_)
    dim = bool(rows) and not final
    active = set(rows)
    stage = (r"forward\ pass" if not losses else r"a\ loss\ at\ every\ step" if not rows
             else r"summed:\ one\ }W_{hh}\mathrm{\ used\ 5\ times" if final
             else r"backward\ from\ }\mathcal{L}_5\mathrm{" if len(rows) == 1
             else r"then\ }\mathcal{L}_4\mathrm{" if len(rows) == 2
             else r"then\ }\mathcal{L}_3\mathrm{" if len(rows) == 3
             else r"and\ so\ on:\ every\ loss")
    c.text(40, 60, rf"$\mathrm{{{stage}}}$", fs=26, color=MUTED, ha="left")
    walking = {}                                 # state index -> gradient of L_5 there (only while L_5 walks alone)
    if list(rows) == [T]:
        walking = {T - 1 - i: FACTOR ** i for i in range(rows[T])}

    # ---- forward graph
    c.node((H0X, Y_H), RH0, label=r"$h_0$", fs=26, lw=4, ec=tint(EDGE, DIM) if dim else EDGE,
           label_color=tint(INK, DIM) if dim else INK)
    for t, x in enumerate(XS):
        prev = H0X if t == 0 else XS[t - 1]
        rp = RH0 if t == 0 else R
        walked = t - 1 in walking and t in walking
        ccol = tint(TERRA, 0.22 + 0.78 * walking[t - 1]) if walked else col(TERRA, True, dim)
        c.arrow((prev, Y_H), (x, Y_H), rp, R, color=ccol, **kw)
        c.arrow((x, Y_X), (x, Y_H), RX, R, color=col(BLUE, True, dim or final), **kw)
        c.arrow((x, Y_H), (x, Y_Y), R, R, color=col(OCHRE, True, dim or final), **kw)
        c.text((prev + x) / 2 + (12 if t == 0 else 0), Y_H - 44, r"$W_{hh}$", fs=24, color=ccol)
        hot_y = not dim or (t + 1) in active
        ec = EDGE if hot_y and not final else tint(EDGE, DIM)
        hk = EDGE if not dim else tint(EDGE, DIM)
        c.node((x, Y_X), RX, label=rf"$x_{{{t + 1}}}$", fs=28, ec=tint(EDGE, DIM) if dim or final else EDGE,
               label_color=tint(INK, DIM) if dim or final else INK)
        c.node((x, Y_H), R, icon="sigmoid", icon_color=ACT if hk == EDGE else tint(ACT, DIM), ec=hk)
        c.node((x, Y_Y), R, label=rf"$\hat{{y}}_{{{t + 1}}}$", fs=28, ec=ec, label_color=INK if ec == EDGE else ec)
        c.text(x + 92, Y_H + 64, rf"$h_{{{t + 1}}}$", fs=26, color=INK if hk == EDGE else tint(INK, DIM))
    c.text(XS[0] - 64, (Y_X + Y_H) / 2, r"$W_{xh}$", fs=24, color=col(BLUE, True, dim or final), ha="right")
    c.text(XS[0] - 64, (Y_H + Y_Y) / 2, r"$W_{hy}$", fs=24, color=col(OCHRE, True, dim or final), ha="right")

    # ---- losses (the sum only in the last frame)
    if losses:
        cx = (XS[0] + XS[-1]) / 2
        for t, x in enumerate(XS):
            on = (t + 1) in active
            ec = TERRA if on and not final else (EDGE if not dim else tint(EDGE, DIM))
            hot = not dim or on
            c.arrow((x, Y_Y), (x, Y_L), R, RL, color=ARROW if hot and not final else tint(ARROW, DIM), lw=3.4,
                    head=24, ls=(0, (5, 4)))
            loss_box(c, x, Y_L, rf"$\mathcal{{L}}_{{{t + 1}}}$", ec=ec, lw=5.0 if on and not final else 4.0)
            if final:
                c.ax.plot([x, cx + (t - 2) * 16], [Y_L - RL, Y_TOT + RL], color=tint(ARROW, 0.6), lw=2.4, zorder=1,
                          solid_capstyle="round")
        if final:
            loss_box(c, cx, Y_TOT, r"$\mathcal{L}$")
            c.text(cx + RL + 18, Y_TOT, r"$= \mathcal{L}_1 + \mathcal{L}_2 + \cdots + \mathcal{L}_5$", fs=26,
                   color=INK, ha="left")

    # ---- backward strips, one per loss, below the graph
    for k, n in rows.items():
        strip(c, k, n, ring=list(rows) == [T])

    # ---- final: every use of W_hh ringed, its gradient a sum of five terms
    if final:
        for t, x in enumerate(XS):
            mid = ((H0X if t == 0 else XS[t - 1]) + x) / 2 + (12 if t == 0 else 0)
            c.ax.add_patch(Ellipse((mid, Y_H - 44), 126, 74, fc="none", ec=TERRA, lw=3.0, zorder=4))
        c.text(H0X + 10, Y_S, r"$\dfrac{\partial \mathcal{L}}{\partial W_{hh}} =$", fs=24)
        for t, x in enumerate(XS):
            c.ax.add_patch(Circle((x, Y_S), 26, fc=TERRA, ec="none", zorder=4))
            c.text(x, Y_S, rf"${t + 1}$", fs=20, color="white")
            if t < T - 1:
                c.text((x + XS[t + 1]) / 2, Y_S, r"$+$", fs=32)
    return c


full = {k: k for k in range(T, 0, -1)}
states = ([dict()] + [dict(losses=True)]
          + [dict(losses=True, rows={T: n}) for n in range(1, T + 1)]
          + [dict(losses=True, rows={T: T, T - 1: T - 1})]
          + [dict(losses=True, rows={T: T, T - 1: T - 1, T - 2: T - 2})]
          + [dict(losses=True, rows=full)]
          + [dict(losses=True, rows=full, final=True)])
frames = []
for i, st in enumerate(states, 1):
    stem = f"d2-s5-bptt-v2-{i}"
    frame(**st).save(stem, OUT)
    frames.append(os.path.join(OUT, stem + ".png"))
frame(**states[-1]).save("d2-s5-bptt-v2", OUT)

ims = [Image.open(p).convert("RGB") for p in frames]
ims = [im.resize((1500, round(1500 * im.height / im.width)), Image.LANCZOS) for im in ims]
dur = [1600, 1800] + [1300] * T + [1800, 1800, 1800, 4500]
ims[0].save(os.path.join(OUT, "d2-s5-bptt-v2.gif"), save_all=True, append_images=ims[1:], duration=dur, loop=0,
            optimize=True)
print("wrote", len(frames), "frames")
