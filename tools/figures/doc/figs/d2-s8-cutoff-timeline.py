"""S8 F.2 "Knowledge cut-off": the weights freeze when the pretraining data is collected.

Dates from one real model card (verified): Llama 3.1, github.com/meta-llama/llama-models,
models/llama3_1/MODEL_CARD.md: "The pretraining data has a cutoff of December 2023"; model release date
"July 23, 2024". "Your use" = November 2026 (the workshop). Gaps computed in months from these dates.
Frame 1: the timeline: data up to the cut-off -> release 7 months later -> use almost 3 years after the cut-off.
Frame 2: the same kind of question about mid-2023 (in the data) and about 2025 (after the cut-off: the model says
it does not know, or invents an answer, F.1).
Frame 3: knowledge near the cut-off is thin: a SCHEMATIC curve (labelled so) of how much text about each month had
been written by the time the data was collected; no real measurement behind its shape.
Outputs d2-s8-cutoff-timeline-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Polygon
from d2_s7_llm_common import (Canvas, INK, MUTED, BLUE, TERRA, OCHRE, SAGE, txt, rbox, arr, progress, render, tint)

NAME = "d2-s8-cutoff-timeline"
CUT, REL, USE = (2023, 12), (2024, 7), (2026, 11)          # cut-off month (data through Dec 2023), release, use


def mi(ym):
    return (ym[0] - 2022) * 12 + (ym[1] - 1)               # months since Jan 2022


M0, M1 = 0, mi((2026, 12)) + 1
GAP_REL = mi(REL) - mi(CUT)                                # 7
GAP_USE = mi(USE) - mi(CUT)                                # 35
CW, CH = 2800, 1250
X0, X1, YT = 120, 2700, 700
STEPS = ["the timeline", "two questions", "thin near the cut-off"]


def xm(m):
    return X0 + (m - M0) / (M1 - M0) * (X1 - X0)


def mark(c, ym, lab1, lab2, col, up=True):
    x = xm(mi(ym) + 0.5)
    c.ax.plot([x, x], [YT - 30, YT + 30], color=col, lw=5, zorder=5)
    y = YT + 80 if up else YT - 80
    txt(c, x, y, lab1, fs=25, color=col)
    txt(c, x, y + 42, lab2, fs=22, color=MUTED)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "knowledge cut-off: the weights stop where the data stops", fs=32, ha="left")
    txt(c, 60, 130, "dates from the Llama 3.1 model card", fs=22, ha="left", color=MUTED)
    # the data band
    xc = xm(mi(CUT) + 1)
    c.ax.add_patch(Rectangle((X0, YT - 26), xc - X0, 52, fc=tint(BLUE, 0.35), ec="none", zorder=2))
    txt(c, X0 + 20, YT, "pretraining data, up to the cut-off", fs=22, ha="left", color=INK, z=8)
    c.ax.plot([xc, X1], [YT, YT], color="#9a9a9a", lw=3, zorder=1)
    arr(c, (X1 - 40, YT), (X1 + 40, YT), color="#9a9a9a", lw=3, head=22)
    for y in range(2022, 2027):
        x = xm(mi((y, 1)))
        c.ax.plot([x, x], [YT + 26, YT + 40], color="#9a9a9a", lw=2)
        txt(c, x + 6, YT + 230, str(y), fs=22, ha="left", color=MUTED)
        c.ax.plot([x, x], [YT + 200, YT + 250], color="#d0d0d0", lw=2)
    mark(c, CUT, "cut-off", "December 2023", INK)
    mark(c, REL, "release", "23 July 2024", INK)
    mark(c, USE, "your use", "November 2026", TERRA)
    yb = YT - 120
    for a, b, lab in ((CUT, REL, f"{GAP_REL} months"), (CUT, USE, f"{GAP_USE} months: almost 3 years")):
        xa, xb = xm(mi(a) + 1), xm(mi(b) + 0.5)
        c.ax.plot([xa, xa, xb, xb], [yb + 20, yb, yb, yb + 20], color=MUTED, lw=2.6)
        txt(c, (xa + xb) / 2, yb - 30, lab, fs=23, color=MUTED)
        yb -= 110
    if f >= 2:
        for ym, q, a, col in (((2023, 6), "a question about mid-2023", "in the data: answered from the weights",
                               SAGE),
                              ((2025, 6), "a question about 2025", "after the cut-off: 'I don't know', or an invention",
                               TERRA)):
            x = xm(mi(ym) + 0.5)
            c.ax.plot([x], [YT], "o", ms=20, color=col, mec="white", mew=2.5, zorder=9)
            c.ax.plot([x, x], [YT + 22, YT + 290], color=col, lw=2, ls=(0, (3, 3)), zorder=1)
        txt(c, xm(mi((2023, 6)) + 0.5), YT + 320, "a question about mid-2023:", fs=22, color=SAGE)
        txt(c, xm(mi((2023, 6)) + 0.5), YT + 356, "in the data", fs=22, color=SAGE)
        txt(c, xm(mi((2025, 6)) + 0.5), YT + 320, "a question about 2025: not in the weights;", fs=22, color=TERRA)
        txt(c, xm(mi((2025, 6)) + 0.5), YT + 356, "it says it does not know, or invents (F.1)", fs=22, color=TERRA)
    if f >= 3:
        # schematic: text written about each month, as collected at the cut-off
        mm = np.linspace(M0, mi(CUT) + 1, 200)
        d = 1 / (1 + np.exp((mm - (mi(CUT) - 5)) / 1.8))
        top = YT - 26
        h = 230
        pts = [(xm(m), top - h * v) for m, v in zip(mm, d)]
        c.ax.add_patch(Polygon([(xm(M0), top)] + pts + [(xm(mm[-1]), top)], closed=True, fc=tint(OCHRE, 0.35),
                               ec=OCHRE, lw=2.6, zorder=1))
        txt(c, xm(4), top - h - 30, "text about each month, as collected (schematic)", fs=22, ha="left",
            color=OCHRE)
        txt(c, xm(2), top - 135, "thin near the cut-off:", fs=22, ha="left", color=INK)
        txt(c, xm(2), top - 98, "less had been written yet", fs=22, ha="left", color=INK)
        arr(c, (xm(11.5), top - 98), (xm(mi(CUT) - 0.5), top - 28), color=INK, lw=2.6, head=20, rad=0.15)
    progress(c, f - 1, STEPS, CW, CH, w=560, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3000, 3500, 5000])
    print("months cut-off -> release", GAP_REL, "| cut-off -> use", GAP_USE)
