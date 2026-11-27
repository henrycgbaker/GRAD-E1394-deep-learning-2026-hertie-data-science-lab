"""v2 (after Henry's comments of 2026-11-26): row 1 shows the GRADIENT walking back from 10 to 3 (terracotta
arrows pointing left, BELOW the grey forward chain: backward pass always below forward), fading in colour step by step (1 at 10 -> 0.03 at 3), the fade
spread evenly over the seven hops so it reads clearly; rows 2 and 3 use generic notation: T tokens, c as a 1 x d_h
vector with no numbers, the clock over positions 1, 2, 3, ..., T-2, T-1, T.

S6 (A2): the three limits of recurrence and what attention does instead, one row each on one canvas.
Each row flips in place from the recurrent picture to the attention picture; nothing else moves.
  row 1  long path      ten positions; recurrence: the signal from 3 reaches 10 after 7 hops, x0.6 per hop
                        (0.6^7 = 0.03, the BPTT figure's factor; drawn as d2-s5-path-length-8);
                        attention: every position has its own arc into 10, the arc from 3 strongest (the weights of
                        d2-s5-path-length-10: softmax of the same hand-picked scores), 1 hop
  row 2  fixed-size     recurrence: a 50-token sentence squeezed by the encoder RNN into the same four numbers c
         state          (C50 of d2-s5-context-bottleneck, recomputed here with its seed and weights);
                        attention: all 50 vectors kept, each output word draws on all of them; the schematic
                        quality-vs-length curves of d2-s5-context-bottleneck (after Bahdanau et al. 2015), the
                        "with attention" curve arriving with the flip
  row 3  sequential     the clock of d2-s5-sequential-parallel: the RNN finishes one state per tick (10 ticks);
         compute        attention computes all ten at tick 1, every input feeding every position
Frames: 1 three RNN rows; 2 row 1 flips; 3 row 2 flips; 4 row 3 flips.
Writes d2-s6-three-limits-1..4.png, .gif, .png (= frame 4).
Colours as in the S5 figures: recurrence terracotta, inputs blue (W_xh), attention plum, activations red."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from d2_common import ACT, BLUE, TERRA, PLUM, MUTED, EDGE, INK, tint
from d2_s5_attn_common import Anim, W, arr

spec = importlib.util.spec_from_file_location("cb", os.path.join(HERE, "d2-s5-context-bottleneck.py"))
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)                     # only computes (its drawing runs under __main__)
C50 = cb.C50

N, SRC, DST = 10, 3, 10
FACTOR = 0.6
SIG = FACTOR ** np.arange(DST - SRC + 1)
scores = np.array([0.2, 0.6, 2.6, 0.4, 0.1, 0.9, 0.3, 0.5, 0.8])     # as d2-s5-path-length
ALPHA = np.exp(scores) / np.exp(scores).sum()
GRAD_TINT = np.linspace(1.0, 0.16, DST - SRC + 1)       # even colour steps: 1 at 10 ... palest at 3

WD, HT = 2500, 1500
ROW = [20, 520, 1010]                           # top of each row
RH = 470
XS = [760 + 186 * i for i in range(N)]
R = 42
GH = "#d4d4d4"
TX = 40                                         # left text column


def nodes(c, y, mark=(), done=lambda p: True, ring=None):
    for i, x in enumerate(XS):
        p = i + 1
        ok = done(p)
        c.node((x, y), R, icon="sigmoid" if ok else None, icon_color=ACT, ec=EDGE if ok else GH,
               fc=tint("#9a9a9a", 0.22) if p in mark else "white", lw=4.2)
        if ring and p in ring:
            from matplotlib.patches import Circle
            c.ax.add_patch(Circle((x, y), R + 12, fc="none", ec=ring[p], lw=4.2, zorder=4))


def head(c, top, num, title, status, col):
    c.text(TX, top + 70, rf"$\mathbf{{{num}}}$" + W(f"  {title}"), fs=32, ha="left")
    for k, line in enumerate(status):
        c.text(TX, top + 140 + 50 * k, line, fs=27, color=col, ha="left")


def divider(c, y):
    c.ax.plot([TX, WD - 40], [y, y], color="#e2e2e2", lw=2, zorder=0)


# ---------------------------------------------------------------- row 1: path length
def row_path(c, attn):
    top = ROW[0]
    y = top + (330 if attn else 250)            # v2: room below for the gradient numbers
    if not attn:
        head(c, top, "1", "long path", [W("7 hops, fading:"), r"$0.6^7 = 0.03$"], TERRA)
    else:
        head(c, top, "1", "long path", [W("1 hop: one weight,"), r"$\alpha = 0.50$" + W(" from 3 to 10")], PLUM)
    OFF = 17                                    # forward chain just above the centre line, gradient below
    for i in range(N - 1):                      # the forward chain: grey, left to right
        c.arrow((XS[i], y - (0 if attn else OFF)), (XS[i + 1], y - (0 if attn else OFF)), R, R,
                color="#ececec" if attn else GH, lw=3.0, head=18)
    if not attn:                                # the gradient from 10 back to 3: right to left, fading
        for j in range(1, DST - SRC + 1):       # hop j: from position DST-j+1 to DST-j
            f = GRAD_TINT[j]
            a, b = XS[DST - j], XS[DST - j - 1]
            c.arrow((a, y + OFF), (b, y + OFF), R, R, color=tint(TERRA, f), lw=2.5 + 6.5 * f, head=16 + 16 * f)
    if attn:
        for i in range(N - 1):
            if i + 1 == SRC:
                continue
            a = ALPHA[i] / ALPHA.max()
            c.arrow((XS[i], y), (XS[DST - 1], y), R, R, color=tint(PLUM, 0.15 + 0.85 * a), lw=1.8 + 5 * a,
                    head=14 + 12 * a, rad=-0.3, z=1)
        c.arrow((XS[SRC - 1], y), (XS[DST - 1], y), R, R, color=PLUM, lw=7, head=34, rad=-0.3, z=2)
    nodes(c, y, mark=(SRC, DST))
    for i, x in enumerate(XS):
        c.text(x, y + R + 36, rf"${i + 1}$", fs=25, color=MUTED)
    c.text(XS[SRC - 1], y + R + 80, W("from"), fs=25)
    c.text(XS[DST - 1], y + R + 80, W("to"), fs=25)
    if not attn:
        for j in range(0, DST - SRC + 1):        # gradient left after j steps back, below the state it reached
            c.text(XS[DST - 1 - j], y + R + 124, f"${round(SIG[j], 2):g}$", fs=28 if j in (0, DST - SRC) else 25,
                   color=tint(TERRA, GRAD_TINT[j]))
    else:
        pass


# ---------------------------------------------------------------- row 2: fixed-size state
def row_state(c, attn):
    top = ROW[1]
    if not attn:
        head(c, top, "2", "fixed-size state", [W("50 tokens squeezed"), W("into the same 4 numbers")], TERRA)
    else:
        head(c, top, "2", "fixed-size state", [W("all 50 vectors kept;"), W("each word draws on them")], PLUM)
    x0, x1 = XS[0] - 40, XS[0] + 860            # sentence span
    yt = top + 90
    step = (x1 - x0) / 50
    for k in range(50):
        c.ax.add_patch(Rectangle((x0 + k * step + 2, yt - 14), step - 4, 28, fc="#cfcfcf", ec="none", zorder=3))
    c.text((x0 + x1) / 2, yt - 46, r"$T$" + W(" tokens"), fs=25)
    xc = (x0 + x1) / 2
    if not attn:
        yf0, yf1 = yt + 30, top + 300
        SC = 100
        c.ax.add_patch(Polygon([(x0, yf0), (x1, yf0), (xc + 2 * SC, yf1), (xc - 2 * SC, yf1)], closed=True,
                               fc="#f0f0f0", ec="#cfcfcf", lw=2, zorder=1))
        arr(c, (xc - 110, (yf0 + yf1) / 2 + 22), (xc + 110, (yf0 + yf1) / 2 + 22), TERRA, lw=4)
        c.text(xc, (yf0 + yf1) / 2 - 28, W("encoder RNN"), fs=24, color=MUTED)
        yc = yf1 + SC / 2
        for j in range(4):                      # generic: 1 x d_h, no numbers; the third cell is the ellipsis
            g = [0.80, 0.55, None, 0.70][j]
            x = xc - 2 * SC + j * SC
            c.ax.add_patch(Rectangle((x, yc - SC / 2), SC, SC, fc="white" if g is None else (g, g, g),
                                     ec="#8a8a8a", lw=1.8, zorder=3))
            if g is None:
                c.text(x + SC / 2, yc, r"$\cdots$", fs=30, z=6)
        c.ax.add_patch(Rectangle((xc - 2 * SC - 3, yc - SC / 2 - 3), 4 * SC + 6, SC + 6, fc="none", ec=INK, lw=4,
                                 zorder=5))
        c.text(xc, yc + SC / 2 + 34, r"$1 \times d_h$", fs=24, color=MUTED)
        c.text(xc - 2 * SC - 20, yc, r"$c$", fs=30, ha="right")
        c.text(xc + 2 * SC + 20, yc, W("all the decoder sees"), fs=24, color=MUTED, ha="left")
    else:
        yv = yt + 40
        for k in range(50):                     # each token keeps its own vector
            for j in range(4):
                g = 0.94 - 0.5 * ((k * 7 + j * 3) % 10) / 10
                c.ax.add_patch(Rectangle((x0 + k * step + 2, yv + j * 16), step - 4, 16, fc=(g, g, g), ec="white",
                                         lw=0.8, zorder=3))
        yo = top + 380
        for k in range(50):
            xk = x0 + (k + 0.5) * step
            c.ax.plot([xk, xc], [yv + 66, yo - 34], color=tint(PLUM, 0.3 + 0.5 * ((k * 13) % 7 == 0)), lw=1.4,
                      zorder=1)
        c.ax.add_patch(FancyBboxPatch((xc - 120, yo - 32), 240, 64, boxstyle="round,pad=0,rounding_size=14",
                                      fc="white", ec=INK, lw=3.6, zorder=3))
        c.text(xc, yo, W("next word"), fs=24, z=6)
        c.text(xc, yo + 62, W("its own mix, made on demand"), fs=24, color=PLUM)
    # quality against length (schematic, as in d2-s5-context-bottleneck)
    px0, px1, py0, py1 = 1880, 2440, top + 90, top + 360
    ax = c.fig.add_axes([px0 / WD, 1 - py1 / HT, (px1 - px0) / WD, (py1 - py0) / HT])
    from plot_style import arrow_axes, LW
    L = np.linspace(5, 62, 200)
    plain = 0.70 - 0.48 / (1 + np.exp(-(L - 33) / 7))
    att = 0.84 - 0.07 / (1 + np.exp(-(L - 52) / 4))
    arrow_axes(ax, (0, 65), (0, 1), xticks=(), yticks=(), xlabel=r"$\mathrm{sentence\ length}\ T$",
               ylabel=r"$\mathrm{quality}$", fs_tick=19, fs_label=22)
    ax.plot(L, plain, color="#3a3a3a", lw=LW + 0.6, solid_capstyle="round")
    ax.text(40, 0.42, r"$\mathrm{one\ fixed}\ c$", fontsize=21, color="#3a3a3a", ha="left")
    if attn:
        ax.plot(L, att, color=PLUM, lw=LW + 0.6, solid_capstyle="round")
        ax.text(8, 0.93, r"$\mathrm{with\ attention}$", fontsize=21, color=PLUM, ha="left")
    c.text(px1, py0 - 44, r"$\mathit{schematic,\ after\ Bahdanau\ et\ al.\ 2015}$", fs=19, color=MUTED, ha="right")


# ---------------------------------------------------------------- row 3: sequential compute
LAB = ["1", "2", "3", None, "T-2", "T-1", "T"]  # generic positions; None = the ellipsis slot
XC = list(np.linspace(XS[0], XS[-1], len(LAB)))


def row_clock(c, attn):
    top = ROW[2]
    y = top + 230
    yx = y + 165
    if not attn:
        head(c, top, "3", "sequential compute", [W("one state per tick:"), r"$T$" + W(" ticks for ") + r"$T$" + W(" words")], TERRA)
    else:
        head(c, top, "3", "sequential compute", [W("all at tick 1:"), W("no word waits")], PLUM)
    real = [k for k, l in enumerate(LAB) if l is not None]
    gap = LAB.index(None)
    for k in range(len(LAB) - 1):               # the chain; arrows into and out of the ellipsis stop at its dots
        a, b = XC[k], XC[k + 1]
        ra = R if LAB[k] is not None else 40
        rb = R if LAB[k + 1] is not None else 40
        c.arrow((a, y), (b, y), ra, rb, color=TERRA if not attn else "#ececec", lw=4.2 if not attn else 3.2,
                head=26 if not attn else 20)
    c.text(XC[gap], y, r"$\cdots$", fs=40, color=MUTED)
    c.text(XC[gap], yx, r"$\cdots$", fs=34, color=MUTED)
    if not attn:
        for k in real:
            c.arrow((XC[k], yx), (XC[k], y), 30, R, color=BLUE, lw=3.4, head=22)
    else:
        for k in real:
            for j in real:
                c.ax.plot([XC[j], XC[k]], [yx - 30, y + R], color=tint(PLUM, 0.32), lw=1.3, zorder=0)
    from matplotlib.patches import Circle
    for k in real:
        sub = LAB[k].replace("-", "{-}")
        c.node((XC[k], yx), 34, label=rf"$x_{{{sub}}}$", fs=19 if len(LAB[k]) == 1 else 13, lw=3.2)
        c.node((XC[k], y), R, icon="sigmoid", icon_color=ACT, ec=EDGE, fc="white", lw=4.2)
        if attn or k == real[-1]:
            c.ax.add_patch(Circle((XC[k], y), R + 12, fc="none", ec=PLUM if attn else TERRA, lw=4.2, zorder=4))
        t = "1" if attn else LAB[k].replace("-", "{-}")
        c.text(XC[k], y - R - 36, rf"${t}$", fs=25, color=(PLUM if attn else (TERRA if k == real[-1] else MUTED)))
    c.text(XC[0] - R - 22, y - R - 36, W("tick"), fs=22, color=MUTED, ha="right")


def frame(k):
    def f(c):
        row_path(c, k >= 2)
        divider(c, ROW[1] - 12)
        row_state(c, k >= 3)
        divider(c, ROW[2] - 12)
        row_clock(c, k >= 4)
    return f


if __name__ == "__main__":
    an = Anim("d2-s6-three-limits-v2", WD, HT)
    an.add(frame(1), 3000)
    an.add(frame(2), 2800)
    an.add(frame(3), 2800)
    an.add(frame(4), 4500)
    an.write_gif()
    an.static(frame(4))
    print("alpha", ALPHA.round(2), "c50", C50.round(2))
