"""d2-s5-day1-day2-analogy: why start with recurrence (S6, "Why start with recurrence?").
  -1  the analogy: Day 1 spatial data : images : CNN; Day 2 sequence data : text : RNN, then attention / transformer,
      then LLM
  -2  the three requirements of sequence data, each ticked for the RNN (far-apart dependencies: in principle)
  -3  the RNN's three limits (long path, fixed-size state, sequential compute), arrows pointing on to attention
d2-s5-day1-day2-analogy.gif plays them; d2-s5-day1-day2-analogy.png = frame 3.
Colours: the RNN terracotta (the recurrence), attention plum (as the attention weights everywhere in Day 2),
ticks sage; the rest ink and grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, rbox, arr, snap, write_gif, TERRA, PLUM, SAGE, tint

NAME = "d2-s5-day1-day2-analogy"
FS = 31
Y1, Y2 = 175, 430                           # Day 1, Day 2 rows
BH = 104
PADB = 56                                   # box width beyond its text


def _measure(items):
    import matplotlib.pyplot as plt
    c = Canvas(1000, 400)
    r = c.fig.canvas.get_renderer()
    out = {k: c.ax.text(0, 0, W(k), fontsize=fs).get_window_extent(r).width for k, fs in items}
    plt.close(c.fig)
    return out


TW = _measure([("spatial data", FS), ("sequence data", FS), ("images", FS), ("text", FS), ("CNN", FS + 3),
               ("RNN", FS + 3), ("attention, transformer", FS), ("LLM", FS + 3)])
WD = max(TW["spatial data"], TW["sequence data"]) + PADB
WEX = 110 + max(TW["images"], TW["text"]) + PADB
WM = max(TW["CNN"], TW["RNN"]) + PADB
WA = TW["attention, transformer"] + PADB
WL = TW["LLM"] + PADB
XL = 30
XD = 240 + WD / 2                           # columns: data, example, model
XE = XD + WD / 2 + 90 + WEX / 2
XM = XE + WEX / 2 + 90 + WM / 2
XA = XM + WM / 2 + 150 + WA / 2             # attention / transformer
XLLM = XA + WA / 2 + 150 + WL / 2           # LLM
CW, CH = int(XLLM + WL / 2 + 40), 860


def img_icon(c, x, y):
    g = 22
    pat = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 1], [0, 1, 0, 0]])
    for i in range(4):
        for j in range(4):
            c.ax.add_patch(Rectangle((x + j * g, y - 2 * g + i * g), g, g, fc="white" if pat[i, j] else "#2a2a2a",
                                     ec="#9aa3ad", lw=0.8, zorder=6))


def text_icon(c, x, y):
    for k, w in enumerate((80, 64, 88, 50)):
        c.ax.plot([x, x + w], [y - 30 + k * 20, y - 30 + k * 20], color="#555555", lw=4, zorder=6,
                  solid_capstyle="round")


def draw(k):
    c = Canvas(CW, CH)
    for x, lab in ((XD, "data"), (XE, "example"), (XM, "model")):
        c.text(x, 52, W(lab), fs=27, color=MUTED)
    # Day 1
    c.text(XL, Y1, W("Day 1", bf=True), fs=32, ha="left")
    rbox(c, XD, Y1, WD, BH, W("spatial data"), ec="#8a8a8a", lw=2.6, fs=FS, r=14)
    rbox(c, XE, Y1, WEX, BH, None, ec="#8a8a8a", lw=2.6, r=14)
    img_icon(c, XE - WEX / 2 + 26, Y1)
    c.text(XE - WEX / 2 + 136, Y1, W("images"), fs=FS, ha="left")
    rbox(c, XM, Y1, WM, BH, W("CNN"), ec=INK, lw=3.4, fs=FS + 3, r=14)
    # Day 2
    c.text(XL, Y2, W("Day 2", bf=True), fs=32, ha="left")
    rbox(c, XD, Y2, WD, BH, W("sequence data"), ec="#8a8a8a", lw=2.6, fs=FS, r=14)
    rbox(c, XE, Y2, WEX, BH, None, ec="#8a8a8a", lw=2.6, r=14)
    text_icon(c, XE - WEX / 2 + 26, Y2)
    c.text(XE - WEX / 2 + 136, Y2, W("text"), fs=FS, ha="left")
    rbox(c, XM, Y2, WM, BH, W("RNN"), ec=TERRA, fc=tint(TERRA, 0.12), lw=5, fs=FS + 3, r=14)
    for y in (Y1, Y2):
        c.text(XD + WD / 2 + 45, y, r"$:$", fs=40, color=DARK)
        c.text(XE + WEX / 2 + 45, y, r"$:$", fs=40, color=DARK)
    att_on = k >= 3
    rbox(c, XA, Y2, WA, BH, W("attention, transformer"), ec=PLUM if att_on else "#8a8a8a",
         fc=tint(PLUM, 0.12) if att_on else "white", lw=5 if att_on else 2.6, fs=FS, r=14)
    rbox(c, XLLM, Y2, WL, BH, W("LLM"), ec="#8a8a8a", lw=2.6, fs=FS + 3, r=14)
    arr(c, (XM + WM / 2 + 8, Y2), (XA - WA / 2 - 10, Y2), color="#8a8a8a", lw=3.4, head=26)
    arr(c, (XA + WA / 2 + 8, Y2), (XLLM - WL / 2 - 10, Y2), color="#8a8a8a", lw=3.4, head=26)
    for x, lab in ((XM, "S6"), (XA, "S7, S8"), (XLLM, "S9, S10")):
        c.text(x, Y2 - BH / 2 - 34, W(lab), fs=25, color="#9a9a9a")
    # the requirements, ticked for the RNN
    if k >= 2:
        ys = [Y2 + 150, Y2 + 225, Y2 + 300]
        reqs = ["any length", "order", "far-apart dependencies"]
        xt = XM - 300
        c.ax.plot([XM, XM], [Y2 + BH / 2 + 4, Y2 + 104], color=TERRA, lw=2.6, zorder=1)
        c.ax.plot([xt - 40, XM + 140], [Y2 + 104, Y2 + 104], color=TERRA, lw=2.6, zorder=1)
        for y, r_ in zip(ys, reqs):
            c.text(xt, y, r"$\checkmark$", fs=34, color=SAGE, ha="left")
            c.text(xt + 56, y, W(r_), fs=28, ha="left")
        c.text(xt + 56, ys[2] + 50, W("(in principle)", it=True), fs=24, color=MUTED, ha="left")
    # the limits, pointing on to attention
    if k >= 3:
        lims = ["long path", "fixed-size state", "sequential compute"]
        xl = XA - WA / 2 + 150
        c.text(xl, Y2 + 150, W("three limits of the RNN"), fs=26, color=DARK, ha="left")
        for i, l_ in enumerate(lims):
            y = Y2 + 225 + i * 70
            c.text(xl, y, W(l_), fs=28, ha="left")
            arr(c, (xl - 24, y), (XA - WA / 2 + 30 + i * 45, Y2 + BH / 2 + 10), color=PLUM, lw=3.2, head=22)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3)]
    draw(3).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 4500], f"{NAME}.gif")
    print(NAME)
