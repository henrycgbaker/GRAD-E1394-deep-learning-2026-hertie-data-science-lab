"""d2-s5-lm-next-token-data: next-token training, the data side only (no model): the text is its own label.
  -1  the inputs: <bos> the court overturned the ban
  -2  + the targets, the same text shifted by one: the court overturned the ban <eos>, with a dashed arrow from
      each input to the target one position to its left (the target at t is the input at t+1)
Same words and canvas width as d2-s5-next-token-train; no title, no note inside the figure."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_common import Canvas, OUT, MUTED, INK
from matplotlib.patches import FancyArrowPatch

NAME = "d2-s5-lm-next-token-data"
INP = ["<bos>", "the", "court", "overturned", "the", "ban"]
TGT = ["the", "court", "overturned", "the", "ban", "<eos>"]
CW, CH = 2400, 460
XS = [720 + 300 * k for k in range(len(INP))]
Y_IN, Y_TG = 100, 360


def tok(w):
    return rf"$\langle\mathrm{{{w[1:-1]}}}\rangle$" if w.startswith("<") else rf"$\mathrm{{{w}}}$"


def draw(k):
    c = Canvas(CW, CH)
    c.text(40, Y_IN, r"$\mathrm{input}\ x_t$", fs=21, ha="left", color=MUTED)
    for x, w in zip(XS, INP):
        c.text(x, Y_IN, tok(w), fs=23, color=INK)
    if k >= 2:
        c.text(40, Y_TG, r"$\mathrm{target}\ y_t$", fs=21, ha="left", color=MUTED)
        for t, (x, w) in enumerate(zip(XS, TGT)):
            c.text(x, Y_TG, tok(w), fs=23, color=INK)
            if t < len(INP) - 1:
                c.ax.add_patch(FancyArrowPatch((XS[t + 1] - 40, Y_IN + 34), (x + 40, Y_TG - 34), arrowstyle="-|>",
                                               mutation_scale=20, lw=2.6, color="#9a9a9a", shrinkA=0, shrinkB=0,
                                               zorder=4, ls=(0, (5, 4)), joinstyle="miter"))
    return c


if __name__ == "__main__":
    for k in (1, 2):
        draw(k).save(f"{NAME}-{k}", OUT)
    draw(2).save(NAME, OUT)
