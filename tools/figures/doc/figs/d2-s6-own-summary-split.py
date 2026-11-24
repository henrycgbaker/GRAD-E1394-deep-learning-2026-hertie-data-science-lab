"""S6 (B2), after Henry's comments of 2026-11-23: d2-s6-own-summary split into two separate figures, with the titles
and explanatory lines taken out of the pictures (they are slide text and captions now), no "mostly ban, some court",
and a thinner arrow from "ban". The arrow widths are the weights of the part-C running example
(d2-s6-attn-unpacked.py: ban 0.52, court 0.17, ...), so this picture and the walk-through agree.
  d2-s6-own-summary-rnn.png   recurrence: one running state, word by word, is all that reaches "it"
  d2-s6-own-summary-attn.png  attention: "it" draws on all nine words directly"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from d2_common import ACT, BLUE, TERRA, PLUM, MUTED, EDGE, INK, tint
from nn_style import Canvas

spec = importlib.util.spec_from_file_location("cu", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
cu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu)                       # data only (its drawing runs under __main__)
SENT, I, a_it = cu.SENT, cu.IT, cu.A[cu.IT]

WD = 2400
_wd = [27 * len(w) for w in SENT]
_x0 = (WD - sum(_wd) - 8 * 116) / 2
XW = [_x0 + sum(_wd[:k]) + 116 * k + _wd[k] / 2 for k in range(9)]
GH = "#d4d4d4"


def it(w):
    return rf"$\mathit{{{w}}}$"


def W(s):
    return r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"


def word(c, x, y, w, on=True, hl=False, fs=31):
    if hl:
        c.ax.add_patch(FancyBboxPatch((x - 40, y - 28), 80, 56, boxstyle="round,pad=0,rounding_size=12",
                                      fc=tint(BLUE, 0.18), ec="none", zorder=1))
    col = (BLUE if hl else INK) if on else "#c4c4c4"
    c.text(x, y, it(w) if not hl else rf"$\mathbf{{\mathit{{{w}}}}}$", fs=fs, color=col)


def rnn():
    c = Canvas(WD, 380)
    yw, yh = 60, 215
    for k, (x, w) in enumerate(zip(XW, SENT)):
        on = k <= I
        word(c, x, yw, w, on=on, hl=k == I)
        if on:
            c.arrow((x, yw + 30), (x, yh), 0, 36, color=BLUE, lw=3, head=20, gap=4)
        if k < 8:
            c.arrow((x, yh), (XW[k + 1], yh), 36, 36, color=TERRA if k < I else GH, lw=4.4 if k < I else 3,
                    head=26 if k < I else 20)
        c.node((x, yh), 36, icon="tanh" if on else None, icon_color=ACT, ec=EDGE if on else GH, lw=4)
    c.ax.add_patch(Circle((XW[I], yh), 50, fc="none", ec=TERRA, lw=5, zorder=4))
    c.text((XW[7] + XW[8]) / 2, yh - 70, W("not read yet"), fs=24, color="#b0b0b0")
    c.text(XW[I], yh + 95, W("all that reaches") + " " + it("it"), fs=26, color=TERRA)
    c.save("d2-s6-own-summary-rnn", HERE)


def attn():
    c = Canvas(WD, 500)
    yw, yt = 60, 400
    amax = a_it.max()
    for k, (x, w) in enumerate(zip(XW, SENT)):
        word(c, x, yw, w, hl=k == I)
        a = a_it[k] / amax
        c.ax.add_patch(FancyArrowPatch((x, yw + 32), (XW[I] + (k - I) * 14, yt - 44), arrowstyle="-|>",
                                       mutation_scale=16 + 14 * a, lw=1.6 + 7 * a, color=tint(PLUM, 0.25 + 0.75 * a),
                                       shrinkA=0, shrinkB=0, zorder=2 + a, connectionstyle="arc3,rad=0.0"))
    c.ax.add_patch(FancyBboxPatch((XW[I] - 150, yt - 40), 300, 80, boxstyle="round,pad=0,rounding_size=16",
                                  fc=tint(BLUE, 0.12), ec=BLUE, lw=4, zorder=4))
    c.text(XW[I], yt, W("new") + " " + rf"$\mathbf{{\mathit{{it}}}}$", fs=30, color=BLUE, z=8)
    c.save("d2-s6-own-summary-attn", HERE)


if __name__ == "__main__":
    rnn()
    attn()
    print("own summary: rnn, attn")
