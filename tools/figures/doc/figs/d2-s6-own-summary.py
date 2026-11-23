"""S6 (B2): a summary made for you, or one you make.  "the court overturned the ban because it was unlawful" twice.
  top     recurrence: one running state, updated word by word, is all that reaches "it"; it was made before anyone
          knew what "it" would need (words after "it" not read yet)
  bottom  attention: "it" draws on all nine words directly; arrow widths = the weights of
          d2-s5-self-attention-it-7 (ban 0.49, court 0.18, unlawful 0.10, the rest 0.03-0.06), no numbers shown
Frames: 1 top only; 2 + bottom.  Writes d2-s6-own-summary-1..2.png, .gif, .png (= frame 2).
Alternate d2-s6-own-summary-alt-1..2.png (+ .gif, .png): the same contrast as an everyday picture, "a summary someone
else wrote" (the nine words squeezed into one pre-written note that is all "it" gets) vs "looking it up yourself"
("it" reads the originals, taking as much of each as it needs; same weights).
Main figure: best when the class has just seen the RNN chain (it keeps S5's grammar).  Alternate: best as the
intuition line, for students who think in terms of notes and sources rather than diagrams."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from d2_common import ACT, BLUE, TERRA, PLUM, MUTED, EDGE, INK, tint
from d2_s5_attn_common import Anim, W, it, arr, softmax, SENT, X9, WQ, WK

A = softmax((X9 @ WQ) @ (X9 @ WK).T / np.sqrt(2))
I = SENT.index("it")
a_it = A[I]
assert a_it.argmax() == SENT.index("ban")

WD, HT = 2400, 1180
_wd = [27 * len(w) for w in SENT]
_x0 = (2400 - sum(_wd) - 8 * 116) / 2
XW = [_x0 + sum(_wd[:k]) + 116 * k + _wd[k] / 2 for k in range(9)]
GH = "#d4d4d4"


def word(c, x, y, w, on=True, hl=False, fs=31):
    if hl:
        c.ax.add_patch(FancyBboxPatch((x - 40, y - 28), 80, 56, boxstyle="round,pad=0,rounding_size=12",
                                      fc=tint(BLUE, 0.18), ec="none", zorder=1))
    col = (BLUE if hl else INK) if on else "#c4c4c4"
    c.text(x, y, it(w) if not hl else rf"$\mathbf{{\mathit{{{w}}}}}$", fs=fs, color=col)


def top(c):
    c.text(40, 52, W("a summary made for you"), fs=33, ha="left")
    c.text(40, 108, W("recurrence: one running state, built word by word before") + " " + it("it") +
           W(" arrived"), fs=26, color=TERRA, ha="left")
    yw, yh = 175, 330
    for k, (x, w) in enumerate(zip(XW, SENT)):
        on = k <= I
        word(c, x, yw, w, on=on, hl=k == I)
        if on:
            c.arrow((x, yw + 30), (x, yh), 0, 36, color=BLUE, lw=3, head=20, gap=4)
        if k < 8:
            c.arrow((x, yh), (XW[k + 1], yh), 36, 36, color=TERRA if k < I else GH, lw=4.4 if k < I else 3,
                    head=26 if k < I else 20)
        c.node((x, yh), 36, icon="tanh" if on else None, icon_color=ACT, ec=EDGE if on else GH, lw=4)
    from matplotlib.patches import Circle
    c.ax.add_patch(Circle((XW[I], yh), 50, fc="none", ec=TERRA, lw=5, zorder=4))
    c.text(XW[I] + 64, yh + 92, W("all that reaches") + " " + it("it"), fs=26, color=TERRA, ha="left")
    c.text(XW[0] - 40, yh + 92, W("everything so far, squeezed into one vector"), fs=25, color=MUTED, ha="left")
    c.text((XW[7] + XW[8]) / 2, yh - 70, W("not read yet"), fs=24, color="#b0b0b0")


Y_B = 600


def bottom(c):
    c.ax.plot([40, WD - 40], [Y_B - 40, Y_B - 40], color="#e2e2e2", lw=2)
    c.text(40, Y_B + 12, W("a summary it makes itself"), fs=33, ha="left")
    c.text(40, Y_B + 68, W("attention:") + " " + it("it") + W(" draws on every word directly, as much of each as it needs"),
           fs=26, color=PLUM, ha="left")
    yw, yt = Y_B + 150, Y_B + 470
    amax = a_it.max()
    for k, (x, w) in enumerate(zip(XW, SENT)):
        word(c, x, yw, w, hl=k == I)
        a = a_it[k] / amax
        c.ax.add_patch(FancyArrowPatch((x, yw + 32), (XW[I] + (k - I) * 14, yt - 44), arrowstyle="-|>",
                                       mutation_scale=16 + 20 * a, lw=1.6 + 13 * a, color=tint(PLUM, 0.25 + 0.75 * a),
                                       shrinkA=0, shrinkB=0, zorder=2 + a, connectionstyle="arc3,rad=0.0"))
    c.ax.add_patch(FancyBboxPatch((XW[I] - 150, yt - 40), 300, 80, boxstyle="round,pad=0,rounding_size=16",
                                  fc=tint(BLUE, 0.12), ec=BLUE, lw=4, zorder=4))
    c.text(XW[I], yt, W("new") + " " + rf"$\mathbf{{\mathit{{it}}}}$", fs=30, color=BLUE, z=8)
    c.text(XW[I], yt + 72, W("mostly") + " " + it("ban") + W(", some") + " " + it("court"), fs=26, color=MUTED)
    c.text(XW[I] - 180, yt, W("made on demand, from the originals"), fs=26, color=PLUM, ha="right")


# ---------------------------------------------------------------- alternate: a note vs the sources
def chip(c, x, y, w, fc="#f2f2f2", ec="#9a9a9a", col=INK, lw=2.2, wd=290):
    c.ax.add_patch(FancyBboxPatch((x - wd / 2, y - 30), wd, 60, boxstyle="round,pad=0,rounding_size=10", fc=fc,
                                  ec=ec, lw=lw, zorder=3))
    c.text(x, y, it(w), fs=27, color=col, z=6)


def alt_left(c):
    x0 = 60
    c.text(x0, 60, W("a summary someone else wrote"), fs=33, ha="left")
    c.text(x0, 108, W("recurrence: a note written in advance"), fs=26, color=TERRA, ha="left")
    xs = [x0 + 160 + 310 * (k % 3) for k in range(9)]
    ys = [230 + 90 * (k // 3) for k in range(9)]
    for k in range(9):
        chip(c, xs[k], ys[k], SENT[k], fc="#f6f6f6", col="#8a8a8a" if k != I else BLUE)
    # the note: one card with scribbled lines
    nx, ny = x0 + 470, 760
    arr(c, (nx, 530), (nx, ny - 130), TERRA, lw=5, head=30)
    c.text(nx + 30, 590, W("squeezed, in order"), fs=24, color=TERRA, ha="left")
    c.ax.add_patch(FancyBboxPatch((nx - 150, ny - 110), 300, 220, boxstyle="round,pad=0,rounding_size=8",
                                  fc="#fbf6ea", ec="#b9a77a", lw=2.6, zorder=3))
    for k, L in enumerate((230, 200, 240, 150)):
        c.ax.plot([nx - 120, nx - 120 + L], [ny - 60 + 40 * k] * 2, color="#c9b98f", lw=6, solid_capstyle="round",
                  zorder=4)
    c.text(nx, ny + 150, W("one note, fixed size: all") + " " + it("it") + W(" gets"), fs=25, color=MUTED)
    c.text(nx, ny + 196, W("did it keep") + " " + it("ban") + W("?"), fs=25, color=TERRA)


def alt_right(c):
    x0 = 1240
    c.ax.plot([x0 - 60, x0 - 60], [40, HT - 40], color="#e2e2e2", lw=2)
    c.text(x0, 60, W("looking it up yourself"), fs=33, ha="left")
    c.text(x0, 108, W("attention:") + " " + it("it") + W(" reads the originals itself"), fs=26,
           color=PLUM, ha="left")
    xs = [x0 + 160 + 310 * (k % 3) for k in range(9)]
    ys = [230 + 90 * (k // 3) for k in range(9)]
    xr, yr = x0 + 470, 760
    amax = a_it.max()
    for k in range(9):
        a = a_it[k] / amax
        chip(c, xs[k], ys[k], SENT[k], fc=tint(PLUM, 0.06 + 0.5 * a), ec=tint(PLUM, 0.3 + 0.7 * a),
             col=BLUE if k == I else INK, lw=1.8 + 2.5 * a)
        c.ax.add_patch(FancyArrowPatch((xs[k], ys[k] + 30), (xr + (k % 3 - 1) * 60, yr - 52),
                                       arrowstyle="-|>", mutation_scale=14 + 18 * a, lw=1.4 + 11 * a,
                                       color=tint(PLUM, 0.2 + 0.8 * a), shrinkA=0, shrinkB=0, zorder=1,
                                       connectionstyle="arc3,rad=0.0"))
    c.ax.add_patch(FancyBboxPatch((xr - 120, yr - 50), 240, 100, boxstyle="round,pad=0,rounding_size=16",
                                  fc=tint(BLUE, 0.12), ec=BLUE, lw=4, zorder=4))
    c.text(xr, yr, W("new") + " " + rf"$\mathbf{{\mathit{{it}}}}$", fs=30, color=BLUE, z=8)
    c.text(xr, yr + 150, W("its own summary, made when needed:"), fs=25, color=MUTED)
    c.text(xr, yr + 196, W("mostly") + " " + it("ban") + W(", some") + " " + it("court"), fs=25, color=PLUM)


if __name__ == "__main__":
    an = Anim("d2-s6-own-summary", WD, HT)
    an.add(top, 3200)
    an.add(lambda c: (top(c), bottom(c)), 4800)
    an.write_gif()
    an.static(lambda c: (top(c), bottom(c)))
    al = Anim("d2-s6-own-summary-alt", WD, 1040)
    al.add(alt_left, 3200)
    al.add(lambda c: (alt_left(c), alt_right(c)), 4800)
    al.write_gif()
    al.static(lambda c: (alt_left(c), alt_right(c)))
    print("weights of it:", a_it.round(2))
