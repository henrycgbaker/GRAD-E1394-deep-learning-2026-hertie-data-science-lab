"""d2-s7-block-flow: the (pre-norm) transformer block in the visual style of Day 1's residual block
(d2-s7-residual-stream-1: outlined boxes, a red skip, Computer Modern labels), first drawn the classic way
(vertical, X on top), then turned on its side so that the two skips straighten into one stream, exactly as the
residual-stream frames do for a single residual block.
  -1  the vertical block: X -> norm -> multi-head self-attention -> (+ skip) = Z -> norm -> FFN -> (+ skip) = X'
  -2  the same, with a small arrow to the block on its side: one red stream X -> Z -> X', the two sub-layers as
      branches that read a normalised copy and add their result back
Every matrix on the stream is n x d (X, Z, X'); only inside the FFN is a row 4d wide.
d2-s7-block-flow-h-K: the side view alone, on its own canvas, with one piece in focus (the others faded):
  1 norm | 2 attention | 3 add (Z) | 4 norm | 5 FFN | 6 add (X') | 7 the whole block, x N | post: post-norm (2017)
Colours: stream / skip dark ink, thick; attention plum, FFN blue (S6 grammar); norms grey outline; data grey.
No titles or sentences in the figure: the slide carries the words."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DATA, C_ATT, C_MLP, C_RES, tint, W, arr, line, plus, rbox, cells,
                          snap, write_gif)

RED = C_RES            # the residual stream / skips: dark ink (red is for non-linearities)
GREYN = "#8a8a8a"
CW, CH = 2440, 1220


def fade(col, on):
    return col if on else tint(col, .35)


def glyph(c, x, y, S=18, cols=4):
    cells(c, x - cols * S / 2, y - 2.5 * S, (5, cols), S, DATA, ec="#9a9a9a", lw=1.1, z=6)


def vertical(c, x=330, xs=660):
    """Classic orientation, top to bottom; x = main path, xs = the skips' path."""
    ys = dict(X=95, t1=185, n1=265, a=385, p1=510, Z=565, t2=625, n2=705, f=825, p2=950, Xp=1075)
    rbox(c, x, ys["X"], 170, 74, r"$X$", ec=INK, fc="white", lw=3.6, fs=32)
    c.text(x + 105, ys["X"], r"$n \times d$", fs=24, color=MUTED, ha="left")
    line(c, (x, ys["X"] + 37), (x, ys["n1"] - 38), color=INK, lw=3.6)
    for t, n, b, p, base, lab in ((ys["t1"], ys["n1"], ys["a"], ys["p1"], C_ATT,
                                   [W("multi-head"), W("self-attention")]),
                                  (ys["t2"], ys["n2"], ys["f"], ys["p2"], C_MLP, [W("FFN"), W("per token")])):
        c.ax.plot([x], [t], "o", ms=14, color=RED, zorder=7)
        rbox(c, x, n, 190, 70, W("norm"), ec=GREYN, fc="white", lw=3.2, fs=25)
        arr(c, (x, n + 35), (x, b - 70), color=INK, lw=3.6, head=22)
        rbox(c, x, b, 380, 140, None, ec=base, fc=tint(base, .14), lw=4, r=18)
        c.text(x, b - 24, lab[0], fs=26)
        c.text(x, b + 24, lab[1], fs=26)
        arr(c, (x, b + 70), (x, p - 40), color=INK, lw=3.6, head=22)
        plus(c, x, p, r=38, color=INK, lw=4.2, z=7)
        line(c, (x, t), (xs, t), color=RED, lw=6)
        line(c, (xs, t), (xs, p), color=RED, lw=6)
        arr(c, (xs, p), (x + 40, p), color=RED, lw=6, head=24)
    line(c, (x, ys["p1"] + 38), (x, ys["n2"] - 35), color=INK, lw=3.6)
    c.text(x - 30, ys["Z"] - 4, r"$Z$", fs=32, ha="right")
    c.text(x + 30, ys["Z"] - 4, r"$n \times d$", fs=24, color=MUTED, ha="left")
    arr(c, (x, ys["p2"] + 38), (x, ys["Xp"] - 40), color=INK, lw=3.6, head=22)
    rbox(c, x, ys["Xp"], 170, 74, r"$X'$", ec=INK, fc="white", lw=3.6, fs=32)
    c.text(x + 105, ys["Xp"], r"$n \times d$", fs=24, color=MUTED, ha="left")
    c.text(xs + 18, (ys["t1"] + ys["p1"]) / 2, W("skip"), fs=24, color=RED, ha="left")
    c.text(xs + 18, (ys["t2"] + ys["p2"]) / 2, W("skip"), fs=24, color=RED, ha="left")


def side(c, x0=900, x1=2330, ys=760, yb=470, focus=None, post=False, bracket=False):
    """On its side: one red stream from X to X'; branches above. focus = index of the piece in full colour
    (1 norm, 2 attention, 3 add, 4 norm, 5 FFN, 6 add); None = all in full colour."""
    def on(i):
        return focus is None or focus == i
    w = x1 - x0
    u = w / 1500                                     # scale so the same drawing fits other widths
    X = lambda v: x0 + v * u                         # noqa: E731
    glyph(c, X(30), ys)
    c.text(X(30), ys - 90, r"$X$", fs=32)
    c.text(X(30), ys + 92, r"$n \times d$", fs=24, color=MUTED)
    line(c, (X(75), ys), (X(1420), ys), color=RED, lw=8, z=2)
    arr(c, (X(1400), ys), (X(1440), ys), color=RED, lw=8, head=34, z=2)
    glyph(c, X(1480), ys)
    c.text(X(1480), ys - 90, r"$X'$", fs=32)
    c.text(X(1480), ys + 92, r"$n \times d$", fs=24, color=MUTED)
    pieces = ((1, 2, 3, 110, 225, 455, 650, C_ATT, [W("multi-head"), W("self-attention")]),
              (4, 5, 6, 800, 915, 1145, 1320, C_MLP, [W("FFN"), W("per token")]))
    for i_n, i_s, i_p, xt, xn, xb, xp, base, lab in pieces:
        c.ax.plot([X(xt)], [ys], "o", ms=14, color=RED, zorder=7)
        line(c, (X(xt), ys), (X(xt), yb), color="#6a6a6a", lw=3.6)
        if not post:
            arr(c, (X(xt), yb), (X(xn) - 58, yb), color="#6a6a6a", lw=3.6, head=22)
            rbox(c, X(xn), yb, 120, 66, W("norm"), ec=fade(GREYN, on(i_n)), fc="white", lw=3.2 if not on(i_n) or focus is None else 4.4,
                 fs=22, color=fade(INK, on(i_n)))
            arr(c, (X(xn) + 58, yb), (X(xb) - 150, yb), color="#6a6a6a", lw=3.6, head=22)
        else:
            arr(c, (X(xt), yb), (X(xb) - 150, yb), color="#6a6a6a", lw=3.6, head=22)
        rbox(c, X(xb), yb, 300, 150, None, ec=fade(base, on(i_s)), fc=tint(base, .14 if on(i_s) else .05),
             lw=4 if focus is None or not on(i_s) else 5.2, r=18)
        c.text(X(xb), yb - 24, lab[0], fs=24, color=fade(INK, on(i_s)))
        c.text(X(xb), yb + 24, lab[1], fs=24, color=fade(INK, on(i_s)))
        line(c, (X(xb) + 150, yb), (X(xp), yb), color="#6a6a6a", lw=3.6)
        arr(c, (X(xp), yb), (X(xp), ys - 40), color="#6a6a6a", lw=3.6, head=22)
        plus(c, X(xp), ys, r=38, color=fade(INK, on(i_p)), lw=4.2 if not (focus == i_p) else 5.4, z=8)
        if post:
            rbox(c, X(xp) + 100, ys, 104, 62, W("norm"), ec=GREYN, fc="white", lw=3.2, fs=22, z=8)
    if not post:
        xz = 725
        glyph(c, X(xz), ys, S=16)
        c.text(X(xz), ys - 80, r"$Z$", fs=30, color=fade(INK, on(3)))
        c.text(X(xz), ys + 84, r"$n \times d$", fs=24, color=MUTED)
    else:                                            # post-norm: Z is what leaves the first norm
        c.text(X(650) + 100, ys - 70, r"$Z$", fs=30)
        c.text(X(650) + 100, ys + 70, r"$n \times d$", fs=24, color=MUTED)
    if bracket:
        xa, xb_ = X(90), X(1370)
        c.ax.plot([xa, xa, xb_, xb_], [ys + 140, ys + 160, ys + 160, ys + 140], color="#555555", lw=4, zorder=1)
        c.text((xa + xb_) / 2, ys + 205, W("one block") + r"$,\ \times N$", fs=28, color="#333333")


def frame(k):
    c = Canvas(CW, CH)
    vertical(c)
    if k >= 2:
        arr(c, (770, 640), (880, 590), color="#9a9a9a", lw=3, head=22, rad=-0.2)
        side(c)
    return c


def frame_h(focus=None, post=False, bracket=False):
    c = Canvas(CW, 900)
    side(c, x0=120, x1=2320, ys=560, yb=250, focus=focus, post=post, bracket=bracket)
    return c


if __name__ == "__main__":
    name = "d2-s7-block-flow"
    frames = [snap(frame(1), f"{name}-1"), snap(frame(2), f"{name}-2")]
    frame(2).save(name, OUT)
    write_gif(frames, [3000, 5000], f"{name}.gif")
    for k in range(1, 7):
        snap(frame_h(focus=k), f"{name}-h-{k}")
    snap(frame_h(bracket=True), f"{name}-h-7")
    snap(frame_h(post=True, bracket=True), f"{name}-h-post")
    print(name, "done")
