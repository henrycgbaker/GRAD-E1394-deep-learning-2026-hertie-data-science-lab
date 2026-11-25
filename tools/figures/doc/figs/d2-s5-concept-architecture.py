"""d2-s5-concept-architecture: why start with recurrence, with the CONCEPT (the layer's idea: convolution, recurrence,
attention; coloured) separated from the ARCHITECTURE built from it (CNN, RNN, transformer, LLM; uncoloured).
Replaces d2-s5-day1-day2-analogy on the slide. Frames, one per click:
  -0  Day 1 and the RNN only (attention, transformer and LLM not yet drawn; same canvas)
  -1  Day 1 spatial data : images : convolution -> CNN;  Day 2 sequence data : text : recurrence -> RNN (S6),
      attention -> transformer (S7, S8), LLM (S9, S10)
  -2  under the RNN, three ticks: the requirements it meets (any length, order, far-apart dependencies in principle)
  -3..-7  the core ideas of language models that start with the RNN, one per click: terracotta arrows fanning down
          and to the left from the RNN box into the empty space, each to its label (encoder, decoder, next-token
          training (teacher forcing), the generation loop (sampling), even attention (Bahdanau et al., 2014; label
          in plum, the attention colour))
  -8  under the ticks, three red crosses: its limits (long path, fixed-size state, sequential compute)
  -9  under attention, three ticks: what attention changes (one hop, a fresh context per step, all positions at once)
On every frame the LLM gets a 'concept' box 'scale*' (white, dotted: not a new layer) and a pale footnote.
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
XM, XA, XL = 1460, 2100, 2680              # S6 column, S7-S8 column, S9-S10 column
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


CONCEPTS = [("encoder", None), ("decoder", None), ("next-token training", "(teacher forcing)"),
            ("the generation loop", "(sampling)"), ("even attention", "(Bahdanau et al., 2014)")]
C_START = (XM - WM / 2 - 6, Y2A + 20)                         # the RNN box's left side
import math
C_END = [(C_START[0] - L * math.cos(math.radians(a)), C_START[1] + L * math.sin(math.radians(a)))
         for a, L in ((6, 240), (17, 300), (27, 380), (36, 460), (45, 560))]   # a fan: steeper and longer, down to the left
                                                                    # (kept under 50 deg to clear the ticks)


def draw(k, llm=True):
    c = Canvas(CW, CH)
    for x, lab in ((XD, "data"), (XE, "example")):
        c.text(x, 50, W(lab), fs=26, color=MUTED)
    # (no concept / architecture key at the top: the slide's text says which is which)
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
    later = k >= 1                         # frame 0: only Day 1 and the RNN
    if later:
        concept(c, XA, Y2C, WA, "attention", PLUM); arch(c, XA, Y2A, WA, "transformer"); link(c, XA, Y2C, Y2A)
        arch(c, XL, Y2A, WL, "LLM")
    if llm and later:                                # the LLM's 'concept' -- not a new layer, so white and dotted, with a footnote
        WLC = WL                           # same width as the LLM box
        rbox(c, XL, Y2C, WLC, BH, W("scale") + r"$^{*}$", ec="#6a6a6a", fc="white", lw=3, fs=FS - 2, r=14,
             ls=(0, (1.2, 2.2)))
        link(c, XL, Y2C, Y2A)
        for i, ln in enumerate((r"$^{*}\,$" + W("not a new layer: an LLM is a", it=True),
                                W("transformer, further along a continuum", it=True))):
            c.text(XL + WLC / 2, Y2A + BH / 2 + 50 + i * 36, ln, fs=21, color="#a0a0a0", ha="right")
    if later:
        arr(c, (XM + WM / 2 + 8, Y2A), (XA - WA / 2 - 10, Y2A), color="#8a8a8a", lw=3.2, head=24)
        arr(c, (XA + WA / 2 + 8, Y2A), (XL - WL / 2 - 10, Y2A), color="#8a8a8a", lw=3.2, head=24)
    for x, lab in ((XM, "S6"), (XA, "S7, S8"), (XL, "S9, S10"))[:3 if later else 1]:
        c.text(x, Y2C - BH / 2 - 32 if (x != XL or llm) else Y2A - BH / 2 - 32, W(lab), fs=23, color="#9a9a9a")
    xt = XM - 230
    nc = max(0, min(k - 2, len(CONCEPTS)))
    if nc:                                 # the core ideas that start with the RNN, fanning out to the lower left
        x0, y0 = C_START
        for (lab, sub), (xe, ye) in list(zip(CONCEPTS, C_END))[:nc]:
            arr(c, (x0, y0), (xe, ye), color=TERRA, lw=3, head=22)
            c.text(xe - 16, ye + 8, W(lab), fs=26, ha="right", color=PLUM if "attention" in lab else INK)
            if sub:
                c.text(xe - 16, ye + 46, W(sub, it=True), fs=21, ha="right", color=MUTED)
    if k >= 2:
        items(c, xt, Y2A + 115, ["any length", "order", "far-apart dependencies"], r"$\checkmark$", SAGE,
              sub="(in principle)")
    if k >= 3 + len(CONCEPTS):
        items(c, xt, Y2A + 115 + 260, ["long path", "fixed-size state", "sequential compute"], r"$\times$", RED)
    if k >= 4 + len(CONCEPTS):
        items(c, XA - 200, Y2A + 115 + 260, ["one hop", "a fresh context per step", "all positions at once"],
              r"$\checkmark$", SAGE)
    return c


if __name__ == "__main__":
    K = 4 + len(CONCEPTS)
    frames = [snap(draw(k), f"{NAME}-{k}") for k in range(0, K + 1)]
    draw(K).save(NAME, OUT)
    write_gif(frames, [2600] * K + [4500], f"{NAME}.gif")
