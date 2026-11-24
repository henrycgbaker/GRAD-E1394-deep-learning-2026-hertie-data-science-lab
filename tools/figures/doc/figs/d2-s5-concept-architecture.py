"""d2-s5-concept-architecture: why start with recurrence, with the CONCEPT (the layer's idea: convolution, recurrence,
attention; coloured) separated from the ARCHITECTURE built from it (CNN, RNN, transformer, LLM; uncoloured).
Replaces d2-s5-day1-day2-analogy on the slide. Frames, one per click:
  -1  Day 1 spatial data : images : convolution -> CNN;  Day 2 sequence data : text : recurrence -> RNN (S5),
      attention -> transformer (S6, S7), LLM (S8, S9)
  -2  under the RNN, three ticks: the requirements it meets (any length, order, far-apart dependencies in principle)
  -3  under the ticks, three red crosses: its limits (long path, fixed-size state, sequential compute)
  -4  under attention, three ticks: what attention changes (one hop, a fresh context per step, all positions at once)
Colours: convolution ochre, recurrence terracotta, attention plum (as everywhere in Day 2); architectures white."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, rbox, arr, snap, write_gif, TERRA, PLUM, SAGE, OCHRE, tint
import importlib.util
spec = importlib.util.spec_from_file_location("an", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "d2-s5-day1-day2-analogy.py"))
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)

NAME = "d2-s5-concept-architecture"
FS = 30
BH = 84
RED = "#b3302f"
XD, XE = 440, 920                          # data, example
XM, XA, XL = 1460, 2100, 2680              # S5 column, S6-S7 column, S8-S9 column
WD, WEX, WM, WA, WL = 400, 330, 330, 420, 230
Y1C, Y1A = 150, 255                        # Day 1: concept, architecture
Y2C, Y2A = 460, 565                        # Day 2
CW, CH = 2860, 1100


def concept(c, x, y, w, lab, col):
    rbox(c, x, y, w, BH, W(lab), ec=col, fc=tint(col, 0.22), lw=4, fs=FS, r=14)


def arch(c, x, y, w, lab):
    rbox(c, x, y, w, BH, W(lab), ec=INK, fc="white", lw=3.2, fs=FS + 2, r=14)


def link(c, x, y0, y1):
    c.ax.plot([x, x], [y0 + BH / 2 + 2, y1 - BH / 2 - 2], color="#8a8a8a", lw=2.6, zorder=1)


def items(c, x, y0, labs, mark, col, sub=None):
    for i, l_ in enumerate(labs):
        y = y0 + i * 66
        c.text(x, y, mark, fs=32, color=col, ha="left")
        c.text(x + 62, y, W(l_), fs=26, ha="left")
    if sub:
        c.text(x + 62, y0 + 2 * 66 + 40, W(sub, it=True), fs=21, color=MUTED, ha="left")


def draw(k):
    c = Canvas(CW, CH)
    for x, lab in ((XD, "data"), (XE, "example")):
        c.text(x, 50, W(lab), fs=26, color=MUTED)
    # legend
    rbox(c, XA - 120, 50, 60, 40, None, ec=TERRA, fc=tint(TERRA, 0.22), lw=3, r=8)
    c.text(XA - 75, 50, W("concept"), fs=22, color=DARK, ha="left")
    rbox(c, XA + 140, 50, 60, 40, None, ec=INK, lw=2.6, r=8)
    c.text(XA + 185, 50, W("architecture"), fs=22, color=DARK, ha="left")
    for y0, y1, day in ((Y1C, Y1A, "Day 1"), (Y2C, Y2A, "Day 2")):
        ym = (y0 + y1) / 2
        c.text(30, ym, W(day, bf=True), fs=30, ha="left")
        rbox(c, XD, ym, WD, BH, W("spatial data" if day == "Day 1" else "sequence data"), ec="#8a8a8a", lw=2.4,
             fs=FS, r=14)
        rbox(c, XE, ym, WEX, BH, None, ec="#8a8a8a", lw=2.4, r=14)
        (an.img_icon if day == "Day 1" else an.text_icon)(c, XE - WEX / 2 + 26, ym)
        c.text(XE - WEX / 2 + 136, ym, W("images" if day == "Day 1" else "text"), fs=FS, ha="left")
        c.text(XD + WD / 2 + 40, ym, r"$:$", fs=38, color=DARK)
        c.text(XE + WEX / 2 + 40, ym, r"$:$", fs=38, color=DARK)
    concept(c, XM, Y1C, WM, "convolution", OCHRE); arch(c, XM, Y1A, WM, "CNN"); link(c, XM, Y1C, Y1A)
    concept(c, XM, Y2C, WM, "recurrence", TERRA); arch(c, XM, Y2A, WM, "RNN"); link(c, XM, Y2C, Y2A)
    concept(c, XA, Y2C, WA, "attention", PLUM); arch(c, XA, Y2A, WA, "transformer"); link(c, XA, Y2C, Y2A)
    arch(c, XL, Y2A, WL, "LLM")
    arr(c, (XM + WM / 2 + 8, Y2A), (XA - WA / 2 - 10, Y2A), color="#8a8a8a", lw=3.2, head=24)
    arr(c, (XA + WA / 2 + 8, Y2A), (XL - WL / 2 - 10, Y2A), color="#8a8a8a", lw=3.2, head=24)
    for x, lab in ((XM, "S5"), (XA, "S6, S7"), (XL, "S8, S9")):
        c.text(x, Y2C - BH / 2 - 32 if x != XL else Y2A - BH / 2 - 32, W(lab), fs=23, color="#9a9a9a")
    xt = XM - 230
    if k >= 2:
        items(c, xt, Y2A + 115, ["any length", "order", "far-apart dependencies"], r"$\checkmark$", SAGE,
              sub="(in principle)")
    if k >= 3:
        items(c, xt, Y2A + 115 + 260, ["long path", "fixed-size state", "sequential compute"], r"$\times$", RED)
    if k >= 4:
        items(c, XA - 200, Y2A + 115 + 260, ["one hop", "a fresh context per step", "all positions at once"],
              r"$\checkmark$", SAGE)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4)]
    draw(4).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 2600, 4500], f"{NAME}.gif")
