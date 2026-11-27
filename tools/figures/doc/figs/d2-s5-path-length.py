"""S5: why attention helps, drawn on a sequence of 10 positions.
d2-s5-path-length-1..10.png (+ .gif; d2-s5-path-length.png = last frame): how far apart are positions 3 and 10?
   1      the ten positions, 3 (from) and 10 (to) marked; the recurrent chain in grey
   2-8    recurrence: the signal from 3 hops one state per frame, scaled by the same factor 0.6 at every hop
          (the BPTT figure's number): 0.6, 0.36, ... 0.6^7 = 0.03 after 7 hops
   9      attention: one direct edge 3 -> 10, 1 hop
   10     attention: every position has its own direct edge into 10; edge colour = attention weight
          (softmax of hand-picked scores in which position 3 scores highest)
d2-s5-sequential-parallel-1..11.png (+ .gif; d2-s5-sequential-parallel.png = last frame): the clock.
   1      nothing computed yet;  2-11: tick 1..10. The RNN finishes one state per tick (state t waits for t-1);
          attention computes all 10 positions at tick 1 and is done. Each node shows the tick it was computed at.
          Inputs x_1..x_10 under each row: x_t -> h_t (blue, W_xh) for the RNN; every input feeds every position
          (thin plum lines) for attention, so nothing is lost by computing them all at once.
Colours: recurrence terracotta (W_hh), attention edges plum tints (attention weights), activations red."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
from PIL import Image
from matplotlib.patches import Circle, FancyArrowPatch
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, PLUM, MUTED, EDGE, INK, tint

N, SRC, DST = 10, 3, 10                        # positions 1..10; from 3 to 10
XS = [150 + 190 * i for i in range(N)]
R = 50
GH = "#d4d4d4"
FACTOR = 0.6
HOPS = DST - SRC
SIG = FACTOR ** np.arange(HOPS + 1)            # signal after 0..7 hops

scores = np.array([0.2, 0.6, 2.6, 0.4, 0.1, 0.9, 0.3, 0.5, 0.8])   # positions 1..9 scored against 10
ALPHA = np.exp(scores) / np.exp(scores).sum()


def gif(stems, durs, out):
    ims = [Image.open(os.path.join(OUT, s + ".png")).convert("RGB") for s in stems]
    ims = [im.resize((1500, round(1500 * im.height / im.width)), Image.LANCZOS) for im in ims]
    ims[0].save(os.path.join(OUT, out), save_all=True, append_images=ims[1:], duration=durs, loop=0, optimize=True)


def title(c, x, y, s, tail="", tail_color=INK, fs=28):
    c.text(x, y, rf"$\mathrm{{{s}}}$", fs=fs, color=INK, ha="left")
    if tail:
        c.text(x + 330, y, rf"$\mathrm{{{tail}}}$", fs=fs, color=tail_color, ha="left")


def position_row(c, y, done=lambda i: True, mark=True, ring=None):
    for i, x in enumerate(XS):
        p = i + 1
        ok = done(p)
        hl = mark and p in (SRC, DST)
        c.node((x, y), R, icon="sigmoid" if ok else None, icon_color=ACT,
               ec=EDGE if ok else GH, fc=tint("#9a9a9a", 0.22) if (hl and ok) else "white")
        if ring and p in ring:
            c.ax.add_patch(Circle((x, y), R + 13, fc="none", ec=ring[p], lw=4.5, zorder=4))


# ---------------------------------------------------------------- path length
YR, YA = 300, 930


def path_frame(hops, attn=0):
    c = Canvas(2000, 1130)
    title(c, 40, 70, "recurrence", (f"{hops}\\ hop" + ("s" if hops != 1 else "")) if hops else "", TERRA)
    for i in range(N - 1):
        p = i + 1                                   # arrow p -> p+1
        on = SRC <= p < SRC + hops
        k = p - SRC + 1                             # hop number
        colr = tint(TERRA, 0.2 + 0.8 * SIG[k]) if on else GH
        c.arrow((XS[i], YR), (XS[i + 1], YR), R, R, color=colr, lw=(2 + 8 * SIG[k]) if on else 3.4,
                head=(18 + 14 * SIG[k]) if on else 22)
    position_row(c, YR)
    for i, x in enumerate(XS):
        c.text(x, YR + R + 40, rf"${i + 1}$", fs=24, color=MUTED)
    c.text(XS[SRC - 1], YR + R + 88, r"$\mathrm{from}$", fs=24, color=INK)
    c.text(XS[DST - 1], YR + R + 88, r"$\mathrm{to}$", fs=24, color=INK)
    c.text(XS[SRC - 1], YR - R - 40, r"$1$", fs=22, color=TERRA)
    for k in range(1, hops + 1):                    # signal left after k hops, above the state it reached
        last = SRC + k == DST
        c.text(XS[SRC - 1 + k], YR - R - 40, f"${round(SIG[k], 2):g}$", fs=26 if last else 22,
               color=TERRA if last else tint(TERRA, 0.35 + 0.65 * SIG[k]))
    if attn:
        title(c, 40, YA - 380, "attention", r"1\ hop", PLUM)
        if attn == 2:                               # every position straight into 10
            for i in range(N - 1):
                if i + 1 == SRC:
                    continue
                a = ALPHA[i] / ALPHA.max()
                c.arrow((XS[i], YA), (XS[DST - 1], YA), R, R, color=tint(PLUM, 0.15 + 0.85 * a),
                        lw=1.6 + 5 * a, head=14 + 12 * a, rad=-0.38, z=1)
        c.arrow((XS[SRC - 1], YA), (XS[DST - 1], YA), R, R, color=PLUM, lw=6.5, head=32, rad=-0.38, z=2)
        position_row(c, YA)
        for i, x in enumerate(XS):
            c.text(x, YA + R + 40, rf"${i + 1}$", fs=24, color=MUTED)
        if attn == 2:                               # the weights into 10 (they sum to 1)
            c.text(XS[0] - R - 20, YA + R + 92, r"$\alpha$", fs=26, color=PLUM, ha="right")
            for i in range(N - 1):
                a = ALPHA[i] / ALPHA.max()
                c.text(XS[i], YA + R + 92, f"${ALPHA[i]:.2f}$", fs=22, color=tint(PLUM, 0.35 + 0.65 * a))
    return c


stems = []
states = [(0, 0)] + [(h, 0) for h in range(1, HOPS + 1)] + [(HOPS, 1), (HOPS, 2)]
for f, (h, a) in enumerate(states, 1):
    stems.append(f"d2-s5-path-length-{f}")
    path_frame(h, a).save(stems[-1], OUT)
path_frame(HOPS, 2).save("d2-s5-path-length", OUT)
gif(stems, [1500] + [700] * HOPS + [1800, 4500], "d2-s5-path-length.gif")

# ---------------------------------------------------------------- sequential versus parallel
YS1, YS2 = 270, 800                            # state rows; their inputs sit DX below
DX, RXI = 200, 36


def inputs(c, y):
    for i, x in enumerate(XS):
        c.node((x, y + DX), RXI, label=rf"$x_{{{i + 1}}}$", fs=20, lw=3.4)


def clock_frame(tick):
    c = Canvas(2000, 1100)
    title(c, 40, YS1 - 170, "RNN", (rf"{tick}\ tick" + ("s" if tick != 1 else "")) if tick else "", TERRA)
    title(c, 40, YS2 - 170, "attention", r"1\ tick" if tick else "", PLUM)
    # RNN: x_t -> h_t, h_{t-1} -> h_t; state t can only start once state t-1 is done
    for i in range(N - 1):
        on = i + 2 <= tick
        c.arrow((XS[i], YS1), (XS[i + 1], YS1), R, R, color=TERRA if on else GH, lw=4.2, head=26)
    for i, x in enumerate(XS):
        c.arrow((x, YS1 + DX), (x, YS1), RXI, R, color=BLUE if i + 1 <= tick else GH, lw=3.4, head=22)
    # attention: every input feeds every position, and no position waits for another
    for i, x in enumerate(XS):
        for j, xj in enumerate(XS):
            c.ax.plot([xj, x], [YS2 + DX - RXI, YS2 + R], color=tint(PLUM, 0.32) if tick >= 1 else "#ececec",
                      lw=1.3, zorder=0, solid_capstyle="round")
    inputs(c, YS1)
    inputs(c, YS2)
    position_row(c, YS1, done=lambda p: p <= tick, mark=False,
                 ring={tick: TERRA} if 1 <= tick <= N else None)
    position_row(c, YS2, done=lambda p: tick >= 1, mark=False,
                 ring={p: PLUM for p in range(1, N + 1)} if tick == 1 else None)
    for i, x in enumerate(XS):
        p = i + 1
        if p <= tick:
            c.text(x, YS1 - R - 40, rf"${p}$", fs=24, color=TERRA if p == tick else MUTED)
        if tick >= 1:
            c.text(x, YS2 - R - 40, r"$1$", fs=24, color=PLUM if tick == 1 else MUTED)
    c.text(XS[0] - R - 20, YS1 - R - 40, r"$\mathrm{tick}$", fs=20, color=MUTED, ha="right")
    c.text(XS[0] - R - 20, YS2 - R - 40, r"$\mathrm{tick}$", fs=20, color=MUTED, ha="right")
    return c


stems = []
for t in range(0, N + 1):
    stems.append(f"d2-s5-sequential-parallel-{t + 1}")
    clock_frame(t).save(stems[-1], OUT)
clock_frame(N).save("d2-s5-sequential-parallel", OUT)
gif(stems, [1200] + [650] * (N - 1) + [4000], "d2-s5-sequential-parallel.gif")
print("done")
