"""d2-s7-block-opt-a: option A of audit item 4 - the S7 block build exactly as before 2026-11-24 (eff15bc^),
regenerated under its own names so the current d2-s6-block-build-* files are untouched. Old colours: MLP sage.

d2-s6-block-build: the (pre-norm) transformer block built piece by piece on one canvas, left to right.
The residual stream is a straight line carrying n x d from X to X'; each sub-layer branches off it, works on a
normalised copy, and adds its result back:   Z = X + MHA(LN(X)),   X' = Z + MLP(LN(Z)).
Frames (one piece each): 1 stream | 2 norm | 3 self-attention | 4 add | 5 norm | 6 MLP (per token, d -> 4d -> d)
| 7 add | 8 the whole block, x N.  -9 / -postnorm: the 2017 post-norm arrangement (norm on the stream, after each add).
-cross: the decoder block of an encoder-decoder (masked self-attention, cross-attention with K, V from the encoder
output, MLP), same canvas and stream.
Shapes are written at every stage: everything on the stream is n x d; only inside the MLP is a row 4d wide.
Colours (S6 grammar): attention plum, MLP sage, layer norm grey, data grey; the newest piece is drawn in full colour,
earlier pieces in a lighter tint; the final frame has everything in full colour."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_ATT, C_MLP, C_Q, C_V, tint, W, rbox, arr, line, plus, cells,
                          snap, write_gif, progress, T)
from d2_common import SAGE
C_MLP = SAGE            # the pre-2026-11-24 MLP colour

CW, CH = 2440, 1220     # 2:1, so boxes and labels stay large at slide width
YS = 770                 # the residual stream
YB = 390                 # the branches
XT1, XN1, XA, XP1 = 225, 370, 715, 1020          # tap, norm, attention, add
XT2, XN2, XM, XP2 = 1270, 1415, 1750, 2045
PN = 123                 # post-norm variant: its norms sit on the stream at XP + PN
XZ = XP1 + PN            # Z between the sub-layers (pre-norm)
NW, NH = 170, 104        # norm box
SUBH = 240               # sub-layer box height
SW_A, SW_M = 500, 470    # sub-layer box widths
STEPS = ["stream", "norm", "attention", "add", "norm", "MLP", "add", "block"]
CAPS = ["the residual stream carries $X$ through: $n \\times d$ in, $n \\times d$ out",
        "layer norm: rescale each token's row, on a copy off the stream",
        "self-attention on the copy: the only place rows exchange information",
        "add the result back: $X + \\mathrm{MHA}(\\mathrm{LN}(X))$, still $n \\times d$",
        "second branch: normalise again",
        "MLP on each row on its own: $d \\to 4d \\to d$",
        "add back: $Z + \\mathrm{MLP}(\\mathrm{LN}(Z))$, still $n \\times d$",
        "one pre-norm block: $n \\times d$ in, $n \\times d$ out, so $N$ of them stack",
        "post-norm (2017 original): norms on the stream, after each add"]
GREYN = "#8a8a8a"
FS_SHAPE = 27


def glyph(c, x, y, cols=4, S=22, fc=DATA, name=None, shape=r"$n \times d$", above=True, ec="#9a9a9a"):
    """A small n x d matrix glyph centred at (x, y): 5 rows."""
    w, h = cols * S, 5 * S
    cells(c, x - w / 2, y - h / 2, (5, cols), S, fc, ec=ec, lw=1.2, z=6)
    if name:
        c.text(x, y - h / 2 - 38 if above else y + h / 2 + 38, name, fs=34, z=8)
    if shape:
        c.text(x, y + h / 2 + 36 if above else y - h / 2 - 36, shape, fs=FS_SHAPE, color=MUTED, z=8)


def draw(k, post=False):
    """k = number of pieces shown (0..7); k = 8 the whole block; post = post-norm variant."""
    c = Canvas(CW, CH)
    full = k >= 8

    def col(base, idx):                                          # newest piece full, earlier pieces lighter
        return base if (full or idx == k) else tint(base, 0.55)

    def ink(idx):
        return INK if (full or idx == k) else "#8a8a8a"

    # ---- the stream
    x_in, x_out = 90, 2350
    lw_s = 8
    pts = [x_in + 65, x_out - 60]
    line(c, (pts[0], YS), (pts[1] - 20, YS), color="#3a3a3a", lw=lw_s, z=2)
    arr(c, (pts[1] - 40, YS), (pts[1], YS), color="#3a3a3a", lw=lw_s, head=36, z=2)
    glyph(c, x_in, YS, name=r"$X$")
    glyph(c, x_out, YS, name=r"$X'$" if k >= 1 else None)
    if k < 1:                                                   # right-aligned so it stays on the canvas
        c.text(x_out + 50, YS - 93, r"$X' = X$", fs=34, z=8, ha="right")
    if k >= 4 and not post:
        glyph(c, XZ, YS, name=r"$Z$", S=18)
    c.text((XT1 + XP1) / 2, YS + 52, W("residual stream"), fs=29, color=MUTED)

    def branch(idx_norm, idx_sub, idx_add, xt, xn, xs, xp, name, base, sub_w, inner):
        if k < idx_norm and not post:
            return
        # tap and the line up to the branch
        c.ax.plot([xt], [YS], "o", ms=16, color="#3a3a3a", zorder=5)
        line(c, (xt, YS), (xt, YB), color="#6a6a6a", lw=4, z=1)
        if not post:
            arr(c, (xt, YB), (xn - NW / 2, YB), color="#6a6a6a", lw=4, head=26)
            rbox(c, xn, YB, NW, NH, W("norm"), ec=col(GREYN, idx_norm), fc="white", lw=3.8, fs=29,
                 color=ink(idx_norm))
            c.text(xn, YB + NH / 2 + 36, r"$n \times d$", fs=FS_SHAPE, color=MUTED)
            x_from = xn + NW / 2
        else:
            x_from = xt
        if k >= idx_sub or post:
            arr(c, (x_from, YB), (xs - sub_w / 2, YB), color="#6a6a6a", lw=4, head=26)
            sc = col(base, idx_sub) if not post else base
            rbox(c, xs, YB, sub_w, SUBH, ec=sc, fc=tint(base, 0.14 if (full or idx_sub == k or post) else 0.07),
                 lw=4.8 if (idx_sub == k) else 4.0, r=20)
            inner(c, xs, YB, ink(idx_sub) if not post else INK, sc)
        elif not post:
            arr(c, (x_from, YB), (x_from + 70, YB), color="#b5b5b5", lw=3.2, head=22, ls=(0, (4, 3)))
        if k >= idx_add or post:
            line(c, (xs + sub_w / 2, YB), (xp, YB), color="#6a6a6a", lw=4)
            arr(c, (xp, YB), (xp, YS - 42), color="#6a6a6a", lw=4, head=26)
            plus(c, xp, YS, r=40, color=ink(idx_add) if not post else INK, lw=4.6, z=7)
            c.text(xp - 18, (YB + YS) / 2 + 40, r"$n \times d$", fs=FS_SHAPE, color=MUTED, ha="right")

    def att_inner(c, x, y, txt_col, ec):
        c.text(x, y - 70, W("self-attention"), fs=31, color=txt_col)
        s = 22
        gx = x - 222                                      # left edge of the 5 x 5 weight grid
        for i in range(5):
            for j in range(5):
                v = [.75, .2, .45, .15, .55][(i + 2 * j) % 5]
                c.ax.add_patch(Rectangle((gx + j * s, y - 28 + i * s), s, s,
                                         fc=tint(C_ATT, .15 + .7 * v), ec="white", lw=1, zorder=7))
        c.text(gx + 5 * s + 22, y - 28 + 2.5 * s, W("across tokens"), fs=26, color=MUTED, ha="left")

    def mlp_inner(c, x, y, txt_col, ec):
        c.text(x, y - 70, W("MLP, per token"), fs=30, color=txt_col)
        s = 22
        yy = y + 8
        blocks = ((x - 191, 3, s), (x - 79, 12, s * 0.6), (x + 125, 3, s))   # d -> 4d -> d (3 -> 12 -> 3 cells)
        for x0, n, w_ in blocks:
            for j in range(n):
                c.ax.add_patch(Rectangle((x0 + j * w_, yy - s / 2), w_, s, fc=tint(C_MLP, .55), ec="white", lw=.8,
                                         zorder=7))
        arr(c, (x - 119, yy), (x - 87, yy), color=DARK, lw=2.6, head=16, z=8)
        arr(c, (x + 85, yy), (x + 117, yy), color=DARK, lw=2.6, head=16, z=8)
        c.text(x - 158, yy + 48, r"$d$", fs=26, color=MUTED)
        c.text(x, yy + 48, r"$4d$", fs=26, color=MUTED)
        c.text(x + 158, yy + 48, r"$d$", fs=26, color=MUTED)

    branch(1, 2, 3, XT1, XN1, XA, XP1, "attention", C_ATT, SW_A, att_inner)
    branch(4, 5, 6, XT2, XN2, XM, XP2, "MLP", C_MLP, SW_M, mlp_inner)

    if post:                                    # the norms sit on the stream, after each add
        for xp in (XP1, XP2):
            rbox(c, xp + PN, YS, 150, 86, W("norm"), ec=GREYN, fc="white", lw=3.6, fs=26, z=8)
    if full or post:                            # the block bracket and x N
        x0, x1 = XT1 - 90, XP2 + 90
        c.ax.plot([x0, x0, x1, x1], [YS + 125, YS + 148, YS + 148, YS + 125], color="#555555", lw=4.4, zorder=1)
        c.text((x0 + x1) / 2, YS + 198, W("one block") + r"$,\ \times N$", fs=32, color="#333333")

    # caption and progress
    c.text(CW / 2, 85, T(CAPS[8 if post else min(k, 7)]), fs=32, color=INK)
    if not post:
        progress(c, STEPS, min(k, 7), CW / 2, CH - 130, w=285, fs=19.5)
    return c


def draw_cross():
    """-cross: the decoder block of an encoder-decoder, on the same canvas and stream: masked self-attention, add;
    cross-attention (queries from the decoder's own stream, keys and values from the encoder output, which enters
    from below), add; MLP, add. Pre-norm, like frame 8. Three sub-layers do not fit side by side with the norms
    beside them, so here each norm sits on its riser (still on the copy, off the stream)."""
    c = Canvas(CW, CH)
    x_in, x_out = 90, 2350
    lw_s = 8
    line(c, (x_in + 65, YS), (x_out - 80, YS), color="#3a3a3a", lw=lw_s, z=2)
    arr(c, (x_out - 100, YS), (x_out - 60, YS), color="#3a3a3a", lw=lw_s, head=36, z=2)
    glyph(c, x_in, YS, name=r"$X$")
    glyph(c, x_out, YS, name=r"$X'$")
    sw, bh = 455, 280                                # sub-layer width and height
    taps = [225, 930, 1635]
    yn = (YS + YB + bh / 2) / 2 - 10                 # the norm box, on the riser
    yk = 1060                                        # the encoder output glyph (below the stream)

    def sub(xt, title, base, inner):
        xs = xt + 62 + sw / 2
        xp = xs + sw / 2 + 62
        c.ax.plot([xt], [YS], "o", ms=16, color="#3a3a3a", zorder=5)
        line(c, (xt, YS), (xt, YB), color="#6a6a6a", lw=4, z=1)
        rbox(c, xt, yn, 152, 80, W("norm"), ec=GREYN, fc="white", lw=3.8, fs=27, z=4)
        arr(c, (xt, YB), (xs - sw / 2, YB), color="#6a6a6a", lw=4, head=24)
        rbox(c, xs, YB, sw, bh, ec=base, fc=tint(base, 0.14), lw=4.4, r=20)
        c.text(xs, YB - 92, W(title), fs=30)
        inner(xs)
        line(c, (xs + sw / 2, YB), (xp, YB), color="#6a6a6a", lw=4)
        arr(c, (xp, YB), (xp, YS - 42), color="#6a6a6a", lw=4, head=26)
        plus(c, xp, YS, r=40, lw=4.6, z=7)
        return xs, xp

    def mini(x0, y0, rows, cols, ok, s=22):
        for i in range(rows):
            for j in range(cols):
                c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s,
                                         fc=tint(C_ATT, .55) if ok(i, j) else "#eeeeee", ec="white", lw=1, zorder=7))

    def masked_inner(x):
        mini(x - 190, YB - 35, 5, 5, lambda i, j: j <= i)
        c.text(x - 50, YB + 2, W("masked"), fs=26, color=MUTED, ha="left")
        c.text(x - 50, YB + 46, W("past only"), fs=26, color=MUTED, ha="left")

    def cross_inner(x):
        mini(x - 200, YB - 35, 5, 7, lambda i, j: True)
        c.text(x - 30, YB + 2, r"$n \times m$", fs=26, color=MUTED, ha="left")
        c.text(x - 30, YB + 46, W("no mask"), fs=26, color=MUTED, ha="left")

    def mlp_inner(x):
        s, yy = 22, YB + 10
        for x0, n, w_ in ((x - 191, 3, s), (x - 79, 12, s * .6), (x + 125, 3, s)):
            for j in range(n):
                c.ax.add_patch(Rectangle((x0 + j * w_, yy - s / 2), w_, s, fc=tint(C_MLP, .55), ec="white", lw=.8,
                                         zorder=7))
        arr(c, (x - 119, yy), (x - 87, yy), color=DARK, lw=2.6, head=16, z=8)
        arr(c, (x + 85, yy), (x + 117, yy), color=DARK, lw=2.6, head=16, z=8)
        c.text(x - 158, yy + 48, r"$d$", fs=26, color=MUTED)
        c.text(x, yy + 48, r"$4d$", fs=26, color=MUTED)
        c.text(x + 158, yy + 48, r"$d$", fs=26, color=MUTED)

    sub(taps[0], "self-attention", C_ATT, masked_inner)
    xs2, _ = sub(taps[1], "cross-attention", C_ATT, cross_inner)
    sub(taps[2], "MLP, per token", C_MLP, mlp_inner)
    c.text((taps[0] + taps[1]) / 2 - 20, YS + 52, W("residual stream"), fs=29, color=MUTED)
    # queries come in from the left (the decoder's normalised copy); keys and values from the encoder, below
    c.text(xs2 - sw / 2 - 16, YB - 34, r"$Q$", fs=30, color=C_Q, ha="right")
    xk = xs2 + 120
    yb = YB + bh / 2
    line(c, (xk, yk - 72), (xk, yb + 34), color=C_V, lw=4.4, z=1)      # passes under the stream (drawn on top)
    arr(c, (xk, yb + 40), (xk, yb), color=C_V, lw=4.4, head=26)
    c.text(xk - 22, (yb + YS) / 2 + 6, r"$K,\ V$", fs=30, color=C_V, ha="right")
    glyph(c, xk, yk, cols=4, S=22, name=None, shape=None, fc=DATA)
    c.text(xk + 75, yk - 20, W("encoder output"), fs=28, ha="left")
    c.text(xk + 75, yk + 26, r"$m \times d$" + W(", the source text"), fs=26, color=MUTED, ha="left")
    # bracket (open where the encoder output comes in) and caption
    x0, x1 = taps[0] - 90, 2260
    c.ax.plot([x0, x0, xk - 40], [YS + 125, YS + 148, YS + 148], color="#555555", lw=4.4, zorder=1)
    c.ax.plot([xk + 40, x1, x1], [YS + 148, YS + 148, YS + 125], color="#555555", lw=4.4, zorder=1)
    c.text((x0 + xk) / 2, YS + 198, W("one decoder block") + r"$,\ \times N$", fs=32, color="#333333")
    c.text(CW / 2, 85, T("decoder block of an encoder-decoder: cross-attention between the two"), fs=32, color=INK)
    return c


if __name__ == "__main__":
    name = "d2-s7-block-opt-a"
    for i, k in enumerate([0, 1, 2, 3, 4, 5, 6, 8]):
        snap(draw(k), f"{name}-{i + 1}")
    snap(draw(8, post=True), f"{name}-postnorm")
    print(name, "8 frames + post-norm")
