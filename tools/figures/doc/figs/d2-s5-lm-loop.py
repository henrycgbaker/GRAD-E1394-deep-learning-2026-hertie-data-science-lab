"""d2-s5-lm-loop: "Run it in a loop and it writes" (S5 part B). Model-agnostic: a plain "language model" box, not the
recurrent chain of d2-s5-generation-loop.
  -1  text so far "the court" -> language model -> a small bar chart over the vocabulary -> the picked token
      "overturned"; muted tags under the parts: text so far, one classification, pick a token
  -2  + the loop: a curved arrow from the picked token back to the end of the text so far, "append, and go again"
  -3  the text so far is "the court overturned" (overturned written by the model), picked: "the"
  -4  "the court overturned the", picked: "ban"
  -5  "the court overturned the ban", picked: <eos>, stop
Given words are ink; words the model wrote are dark ochre (the head's colour), in the text and in the picked-token
box alike. The text box is sized for the longest text from frame 1 on, so nothing moves between frames.
The bar heights are hand-specified (an illustration). d2-s5-lm-loop.gif plays them; d2-s5-lm-loop.png = frame 5."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, W, T, rbox, arr, snap, write_gif

NAME = "d2-s5-lm-loop"
GEN = "#a37b25"                                # generated words: a dark ochre (OCHRE is too light for text)
WORDS = ["the", "court", "overturned", "the", "ban"]
N_GIVEN = 2
PICKS = {1: "overturned", 2: "overturned", 3: "the", 4: "ban", 5: "<eos>"}
NBARS = 14
WIN = {1: 4, 2: 4, 3: 9, 4: 2, 5: 13}         # which bar is the picked token (13 = <eos>, last)
rng = np.random.default_rng(11)
BASE = {k: rng.uniform(0.06, 0.32, NBARS) for k in range(1, 6)}
BASE[2] = BASE[1]                              # frame 2 only adds the loop: same step, same bars

CW, CH = 2560, 740
YC = 505
FS_T = 34
TX0, TBX0 = 72, 36                            # text start, text box left edge
XM, WM, HM = 1290, 300, 172                    # language model box
XB, WB, HB = 1680, 270, 150                    # bars: centre, width, max height
XP, WP, HP = 2160, 386, 104                    # picked-token box
Y_TAG = YC + 145


def tok(w, bf=False):
    if w == "<eos>":
        return r"$\langle\mathbf{eos}\rangle$" if bf else r"$\langle\mathrm{eos}\rangle$"
    return W(w, bf=bf)


def word_x(c):
    """Left x of each word of the full sentence, measured once on the full string (so prefixes line up)."""
    r = c.fig.canvas.get_renderer()

    def width(s):
        t = c.ax.text(0, 0, W(s), fontsize=FS_T)
        bb = t.get_window_extent(r).transformed(c.ax.transData.inverted())
        t.remove()
        return bb.x1 - bb.x0

    xs = [TX0 + width(" ".join(WORDS[:i + 1])) - width(WORDS[i]) for i in range(len(WORDS))]
    return xs, TX0 + width(" ".join(WORDS))


def draw(k):
    c = Canvas(CW, CH)
    xs, x_end = word_x(c)
    TBX1 = x_end + 40
    # text so far: box sized for the full sentence
    c.ax.add_patch(FancyBboxPatch((TBX0, YC - 60), TBX1 - TBX0, 120, boxstyle="round,pad=0,rounding_size=16",
                                  fc="white", ec="#8a8a8a", lw=2.8, zorder=1))
    n = N_GIVEN + max(0, k - 2)
    for i in range(n):
        c.ax.text(xs[i], YC, W(WORDS[i]), fontsize=FS_T, color=INK if i < N_GIVEN else GEN, ha="left",
                  va="center", zorder=7)
    c.text((TBX0 + TBX1) / 2, Y_TAG, W("text so far"), fs=25, color=MUTED)
    # model
    arr(c, (TBX1 + 16, YC), (XM - WM / 2 - 14, YC), color="#8a8a8a", lw=3.4, head=26)
    rbox(c, XM, YC, WM, HM, None, ec=INK, lw=3.4, r=16)
    c.text(XM, YC - 31, W("language"), fs=31)
    c.text(XM, YC + 33, W("model"), fs=31)
    # bars over the vocabulary
    arr(c, (XM + WM / 2 + 12, YC), (XB - WB / 2 - 20, YC), color="#8a8a8a", lw=3.4, head=26)
    pitch = WB / NBARS
    bw = pitch * 0.62
    base = YC + HB / 2
    h = BASE[k].copy()
    h[WIN[k]] = 1.0
    for i in range(NBARS):
        x = XB - WB / 2 + i * pitch + (pitch - bw) / 2
        c.ax.add_patch(Rectangle((x, base - h[i] * HB), bw, h[i] * HB, fc="#3a3a3a" if i == WIN[k] else "#cfcfcf",
                                 ec="none", zorder=3))
    c.ax.plot([XB - WB / 2 - 6, XB + WB / 2 + 6], [base, base], color="#9a9a9a", lw=1.8, zorder=4,
              solid_capstyle="butt")
    c.text((XM - WM / 2 + XB + WB / 2) / 2, Y_TAG, W("one classification"), fs=25, color=MUTED)
    # picked token
    arr(c, (XB + WB / 2 + 18, YC), (XP - WP / 2 - 14, YC), color="#8a8a8a", lw=3.4, head=26)
    rbox(c, XP, YC, WP, HP, None, ec="#8a8a8a", lw=2.8, r=16)
    c.text(XP, YC, tok(PICKS[k], bf=True), fs=32, color=GEN)
    if PICKS[k] == "<eos>":
        c.text(XP + WP / 2 + 24, YC, W("stop", bf=True), fs=30, ha="left")
    c.text(XP, Y_TAG, W("pick a token"), fs=25, color=MUTED)
    # the loop: back to the end of the text so far
    if k >= 2:
        a, b = (XP, YC - HP / 2 - 12), (x_end - 30, YC - 60 - 12)
        c.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=28, lw=3.8, color=GEN, shrinkA=0,
                                       shrinkB=0, zorder=2, joinstyle="miter", connectionstyle="arc3,rad=0.42"))
        c.text((a[0] + b[0]) / 2, 128, W("append, and go again"), fs=28, color=INK)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4, 5)]
    draw(5).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 2200, 2200, 4500], f"{NAME}.gif")
    print(NAME)
