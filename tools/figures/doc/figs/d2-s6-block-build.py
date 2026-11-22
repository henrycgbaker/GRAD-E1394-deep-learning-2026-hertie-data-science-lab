"""d2-s6-block-build: the (pre-norm) transformer block built piece by piece on one canvas, left to right.
The residual stream is a straight line carrying n x d from X to X'; each sub-layer branches off it, works on a
normalised copy, and adds its result back:   Z = X + MHA(LN(X)),   X' = Z + MLP(LN(Z)).
Frames (one piece each): 1 stream | 2 norm | 3 self-attention | 4 add | 5 norm | 6 MLP (per token, d -> 4d -> d)
| 7 add | 8 the whole block, x N.  -9 / -postnorm: the 2017 post-norm arrangement (norm on the stream, after each add).
Shapes are written at every stage: everything on the stream is n x d; only inside the MLP is a row 4d wide.
Colours (S6 grammar): attention plum, MLP sage, layer norm grey, data grey; the newest piece is drawn in full colour,
earlier pieces in a lighter tint; the final frame has everything in full colour."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_ATT, C_MLP, tint, W, rbox, arr, line, plus, cells,
                          snap, write_gif, progress, T)

CW, CH = 2900, 1000
YS = 610                 # the residual stream
YB = 330                 # the branches
XT1, XN1, XA, XP1 = 520, 680, 990, 1290          # tap, norm, attention, add
XT2, XN2, XM, XP2 = 1560, 1720, 2050, 2380
STEPS = ["stream", "norm", "attention", "add", "norm", "MLP", "add", "block"]
CAPS = ["the residual stream carries $X$ through unchanged: $n \\times d$ in, $n \\times d$ out",
        "layer norm: rescale each token's row, on a copy that branches off the stream",
        "self-attention on the normalised copy: the only place rows exchange information",
        "add the result back onto the stream: $X + \\mathrm{MHA}(\\mathrm{LN}(X))$, still $n \\times d$",
        "second branch: normalise again",
        "MLP on each row on its own: $d \\to 4d \\to d$",
        "add back: $Z + \\mathrm{MLP}(\\mathrm{LN}(Z))$, still $n \\times d$",
        "one pre-norm block: $n \\times d$ in, $n \\times d$ out, so $N$ of them stack",
        "post-norm (2017 original): the norms sit on the stream itself, after each add"]
GREYN = "#8a8a8a"


def glyph(c, x, y, cols=4, S=22, fc=DATA, name=None, shape=r"$n \times d$", above=True, ec="#9a9a9a"):
    """A small n x d matrix glyph centred at (x, y): 5 rows."""
    w, h = cols * S, 5 * S
    cells(c, x - w / 2, y - h / 2, (5, cols), S, fc, ec=ec, lw=1.2, z=6)
    if name:
        c.text(x, y - h / 2 - 34 if above else y + h / 2 + 34, name, fs=26, z=8)
    if shape:
        c.text(x, y + h / 2 + 32 if above else y - h / 2 - 32, shape, fs=21, color=MUTED, z=8)


def draw(k, post=False):
    """k = number of pieces shown (0..7); k = 8 the whole block; post = post-norm variant."""
    c = Canvas(CW, CH)
    full = k >= 8

    def col(base, idx):                                          # newest piece full, earlier pieces lighter
        return base if (full or idx == k) else tint(base, 0.55)

    def ink(idx):
        return INK if (full or idx == k) else "#8a8a8a"

    # ---- the stream
    x_in, x_out = 170, 2740
    lw_s = 7
    pts = [x_in + 70, x_out - 70]
    line(c, (pts[0], YS), (pts[1] - 20, YS), color="#3a3a3a", lw=lw_s, z=2)
    arr(c, (pts[1] - 40, YS), (pts[1], YS), color="#3a3a3a", lw=lw_s, head=34, z=2)
    glyph(c, x_in, YS, name=r"$X$")
    glyph(c, x_out, YS, name=r"$X'$" if k >= 1 else r"$X' = X$")
    if k >= 4 and not post:
        glyph(c, (XP1 + XT2) / 2 + 20, YS, name=r"$Z$", S=18)
    c.text(400, YS + 50, W("residual stream"), fs=22, color=MUTED)

    def branch(idx_norm, idx_sub, idx_add, xt, xn, xs, xp, name, base, sub_w, inner):
        if k < idx_norm and not post:
            return
        # tap and the line up to the branch
        c.ax.plot([xt], [YS], "o", ms=14, color="#3a3a3a", zorder=5)
        line(c, (xt, YS), (xt, YB), color="#6a6a6a", lw=3.6, z=1)
        if not post:
            arr(c, (xt, YB), (xn - 75, YB), color="#6a6a6a", lw=3.6, head=24)
            rbox(c, xn, YB, 150, 90, W("norm"), ec=col(GREYN, idx_norm), fc="white", lw=3.4, fs=24,
                 color=ink(idx_norm))
            c.text(xn, YB + 72, r"$n \times d$", fs=20, color=MUTED)
            x_from = xn + 75
        else:
            x_from = xt
        if k >= idx_sub or post:
            arr(c, (x_from, YB), (xs - sub_w / 2, YB), color="#6a6a6a", lw=3.6, head=24)
            sc = col(base, idx_sub) if not post else base
            rbox(c, xs, YB, sub_w, 170, ec=sc, fc=tint(base, 0.14 if (full or idx_sub == k or post) else 0.07),
                 lw=4.4 if (idx_sub == k) else 3.6, r=18)
            inner(c, xs, YB, ink(idx_sub) if not post else INK, sc)
        elif not post:
            arr(c, (x_from, YB), (x_from + 70, YB), color="#b5b5b5", lw=3.0, head=20, ls=(0, (4, 3)))
        if k >= idx_add or post:
            line(c, (xs + sub_w / 2, YB), (xp, YB), color="#6a6a6a", lw=3.6)
            arr(c, (xp, YB), (xp, YS - 38), color="#6a6a6a", lw=3.6, head=24)
            plus(c, xp, YS, r=36, color=ink(idx_add) if not post else INK, lw=4.2, z=7)
            c.text(xp + 22, (YB + YS) / 2, r"$n \times d$", fs=20, color=MUTED, ha="left")

    def att_inner(c, x, y, txt_col, ec):
        c.text(x, y - 52, W("self-attention"), fs=25, color=txt_col)
        A = np.tril(np.ones((5, 5))) * 0 + np.array([[.7, .1, .1, .05, .05]] * 5)
        s = 17
        gx = x - 110
        for i in range(5):
            for j in range(5):
                v = [.75, .2, .45, .15, .55][(i + 2 * j) % 5]
                c.ax.add_patch(Rectangle((gx - 2.5 * s + j * s, y - 22 + i * s), s, s, fc=tint(C_ATT, .15 + .7 * v),
                                         ec="white", lw=1, zorder=7))
        c.text(gx + 2.5 * s + 22, y - 22 + 2.5 * s, W("across tokens"), fs=20, color=MUTED, ha="left")

    def mlp_inner(c, x, y, txt_col, ec):
        c.text(x, y - 50, W("MLP, per token"), fs=25, color=txt_col)
        s = 18
        yy = y + 18
        for x0, n, w_ in ((x - 190, 4, s), (x - 80, 16, s * 0.6), (x + 134, 4, s)):
            for j in range(n):
                c.ax.add_patch(Rectangle((x0 + j * w_, yy - s / 2), w_, s, fc=tint(C_MLP, .55), ec="white", lw=.8,
                                         zorder=7))
        arr(c, (x - 112, yy), (x - 82, yy), color=DARK, lw=2.4, head=14, z=8)
        arr(c, (x + 100, yy), (x + 128, yy), color=DARK, lw=2.4, head=14, z=8)
        c.text(x - 154, yy + 36, r"$d$", fs=20, color=MUTED)
        c.text(x + 6, yy + 36, r"$4d$", fs=20, color=MUTED)
        c.text(x + 170, yy + 36, r"$d$", fs=20, color=MUTED)

    branch(1, 2, 3, XT1, XN1, XA, XP1, "attention", C_ATT, 400, att_inner)
    branch(4, 5, 6, XT2, XN2, XM, XP2, "MLP", C_MLP, 440, mlp_inner)

    if post:                                    # the norms sit on the stream, after each add
        for xp in (XP1, XP2):
            rbox(c, xp + 150, YS, 150, 80, W("norm"), ec=GREYN, fc="white", lw=3.4, fs=24, z=8)
    if full or post:                            # the block bracket and x N
        x0, x1 = XT1 - 120, XP2 + 100
        c.ax.plot([x0, x0, x1, x1], [YS + 120, YS + 140, YS + 140, YS + 120], color="#555555", lw=4, zorder=1)
        c.text((x0 + x1) / 2, YS + 180, W("one block") + r"$,\ \times N$", fs=28, color="#333333")

    # caption and progress
    c.text(CW / 2, 95, T(CAPS[8 if post else min(k, 7)]), fs=26, color=INK)
    if not post:
        progress(c, STEPS, min(k, 7), CW / 2, CH - 115, w=320)
    return c


if __name__ == "__main__":
    name = "d2-s6-block-build"
    frames, durs = [], []
    for i, k in enumerate([0, 1, 2, 3, 4, 5, 6, 8]):
        frames.append(snap(draw(k), f"{name}-{i + 1}"))
        durs.append(2200 if k < 8 else 4500)
    draw(8).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    snap(draw(8, post=True), f"{name}-9")
    draw(8, post=True).save(f"{name}-postnorm", OUT)
    print(name, len(frames), "frames + post-norm")
