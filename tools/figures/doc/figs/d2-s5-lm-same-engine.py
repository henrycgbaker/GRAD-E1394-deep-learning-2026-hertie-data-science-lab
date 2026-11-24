"""d2-s5-lm-same-engine: "You have done this before" (S5 part B, the pivot into language modelling).
Three rows on one grid, the same middle columns in every row (a plain model box, then a probability per class):
  -1  column headers + row 1, tabular: age / income / district -> model -> bars over K = 3 -> votes: yes,
      recorded by a person
  -2  + row 2, image: a pixel-grid icon -> model -> bars over K = 10 -> highway, an annotator
  -3  + row 3, text: the court overturned the -> model -> bars over V (many thin bars) -> ban, the text itself: its
      next word; row 3 boxed (as the seq2seq panel of d2-s5-seq-tasks-6), "the text itself" bold
Column headers capitalised on a light grey band. Only the input and the source of the label differ between rows. Muted "Day 1" / "Day 2" tags at the far left.
d2-s5-lm-same-engine.gif plays them; d2-s5-lm-same-engine.png = frame 3. No title or notes inside the figure.
Colours: data and plain structure ink and greys; the predicted class's bar dark; the row-3 box BLUE as in
d2-s5-seq-tasks."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, BLUE, tint, W, T, rbox, arr, snap, write_gif

NAME = "d2-s5-lm-same-engine"
CW, CH = 2880, 1050
GREY_EC = "#8a8a8a"
BAR_DARK, BAR_LIGHT = "#3a3a3a", "#cfcfcf"
Y_HEAD = 152                                  # baseline row of the column headers (2-line headers go above it)
YR = [330, 600, 880]                          # row centres
X_DAY, X_BRK, X_ROW = 20, 176, 236            # day tag, its bracket, bold row labels
XI = 812                                      # input column centre
XI_R = XI + 372                               # input column right edge (arrows start here in every row)
XM, WM, HM = 1390, 240, 104                   # model box
XB, WB, HB = 1745, 270, 104                   # bars: centre x, total width, max height
XY = 2135                                     # label y column centre
XS = 2346                                     # "the label comes from" column, left edge
FS = 29


def Tc(s):
    """T() with a properly spaced colon."""
    return T(s).replace("{:}", r"}\text{:}\mathrm{")


def bars(c, y, heights, note):
    n = len(heights)
    pitch = WB / n
    bw = pitch * (0.62 if n < 20 else 0.6)
    x0 = XB - WB / 2
    base = y + HB / 2
    win = int(np.argmax(heights))
    for i, h in enumerate(heights):
        c.ax.add_patch(Rectangle((x0 + i * pitch + (pitch - bw) / 2, base - h * HB), bw, h * HB,
                                 fc=BAR_DARK if i == win else BAR_LIGHT, ec="none", zorder=3))
    c.ax.plot([x0 - 6, x0 + WB + 6], [base, base], color="#9a9a9a", lw=1.8, zorder=4, solid_capstyle="butt")
    c.text(XB, base + 40, note, fs=23, color=MUTED)


def middle(c, y, heights, note):
    arr(c, (XI_R, y), (XM - WM / 2 - 12, y), color="#8a8a8a", lw=3.4, head=26)
    rbox(c, XM, y, WM, HM, W("model"), ec=INK, lw=3.4, fs=FS + 1, r=14)
    arr(c, (XM + WM / 2 + 10, y), (XB - WB / 2 - 22, y), color="#8a8a8a", lw=3.4, head=26)
    bars(c, y, heights, note)


def table_strip(c, y):
    w, h = 196, 78
    x0 = XI - 1.5 * w
    for j, lab in enumerate(("age", "income", "district")):
        c.ax.add_patch(Rectangle((x0 + j * w, y - h / 2), w, h, fc="#ececec", ec=GREY_EC, lw=1.8, zorder=3))
        c.text(x0 + (j + .5) * w, y, W(lab), fs=25, z=6)


def img_icon(c, y, g=30):
    pat = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 1], [0, 1, 0, 0]])
    x0 = XI - 2 * g
    for i in range(4):
        for j in range(4):
            c.ax.add_patch(Rectangle((x0 + j * g, y - 2 * g + i * g), g, g, fc="white" if pat[i, j] else "#2a2a2a",
                                     ec="#9aa3ad", lw=0.8, zorder=6))


def row_label(c, y, s):
    c.text(X_ROW, y, W(s, bf=True), fs=FS + 1, ha="left")


def day_tag(c, y0, y1, s):
    c.ax.plot([X_BRK + 14, X_BRK, X_BRK, X_BRK + 14], [y0, y0, y1, y1], color="#9a9a9a", lw=2.2, zorder=2,
              solid_capstyle="butt")
    c.text(X_DAY, (y0 + y1) / 2, W(s), fs=25, color="#9a9a9a", ha="left")


rng = np.random.default_rng(3)
H_TAB = [0.22, 1.0, 0.12]
H_IMG = [0.10, 0.18, 0.06, 1.0, 0.14, 0.08, 0.22, 0.05, 0.12, 0.09]
H_TXT = list(np.round(rng.uniform(0.04, 0.26, 24), 2))
H_TXT[8] = 1.0


def draw(k):
    c = Canvas(CW, CH)
    # column headers, capitalised, on a light grey band; two-line headers stack upwards from the common baseline
    c.ax.add_patch(FancyBboxPatch((X_ROW - 26, Y_HEAD - 2 * 48 - 34), CW - 18 - (X_ROW - 26), 2 * 48 + 68,
                                  boxstyle="round,pad=0,rounding_size=18", fc="#efefef", ec="none", zorder=0))
    for x, lines, ha in ((XI, ["Input $x$"], "center"), (XM, ["Model"], "center"),
                         (XB, ["Output:", "a probability", "per class"], "center"), (XY, ["Label $y$"], "center"),
                         (XS, ["The label", "comes from"], "left")):
        for i, s in enumerate(reversed(lines)):
            c.text(x, Y_HEAD - i * 48, Tc(s), fs=25, color="#555555", ha=ha)
    # row 1: tabular
    row_label(c, YR[0], "tabular")
    table_strip(c, YR[0])
    middle(c, YR[0], H_TAB, T("one of $K$ classes"))
    c.text(XY, YR[0], Tc("votes: yes"), fs=FS)
    c.text(XS, YR[0], W("recorded by a person"), fs=27, ha="left")
    if k >= 2:
        row_label(c, YR[1], "image")
        img_icon(c, YR[1])
        middle(c, YR[1], H_IMG, T("one of $K$ classes"))
        c.text(XY, YR[1], W("highway"), fs=FS)
        c.text(XS, YR[1], W("an annotator"), fs=27, ha="left")
        day_tag(c, YR[0] - 70, YR[1] + 70, "Day 1")
    if k >= 3:
        y = YR[2]
        c.ax.add_patch(FancyBboxPatch((X_ROW - 26, y - 128), CW - 18 - (X_ROW - 26), 268,
                                      boxstyle="round,pad=0,rounding_size=26", fc=tint(BLUE, 0.1), ec=BLUE, lw=4.5,
                                      zorder=0))
        row_label(c, y, "text")
        c.text(XI, y, W("the court overturned the"), fs=FS)
        middle(c, y, H_TXT, T("one of $V$ tokens"))
        c.text(XY, y, W("ban"), fs=FS)
        c.text(XS, y - 29, Tc("the text itself:").replace("mathrm", "mathbf"), fs=27, ha="left")
        c.text(XS, y + 31, W("its next word"), fs=27, ha="left")
        day_tag(c, y - 70, y + 70, "Day 2")
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3)]
    draw(3).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 4500], f"{NAME}.gif")
    print(NAME)
