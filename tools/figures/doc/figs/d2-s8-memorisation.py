"""S8 F.3 "Memorisation": verbatim recall of text seen many times vs paraphrase of text seen once.

Generation-loop grammar in compact form: prompt tokens grey, written tokens ochre, and under each written token the
top 3 of its next-token distribution (the written one dark).
  lane 1: a famous public-domain text (Dickens, A Tale of Two Cities, 1859), duplicated across the web:
          "It was the best of times, it was the" -> "worst of times ," with every step a spike (p ~ 1)
  lane 2: a rare text the model saw once (an invented parish-council minute: "The council resolved that the
          footpath by the mill be closed"): the model writes the gist in other words ("path near the mill"), every
          step spread out
  inset (frame 3): more copies in the training data -> more verbatim recall. SCHEMATIC curve, labelled so; the
          direction follows Carlini et al. 2023 ("Quantifying memorization across neural language models": memorisation
          grows with model size, duplication and prompt length); the shape is not their data.
All probabilities are hand-specified and labelled illustrative.
Frames: 1 lane 1; 2 + lane 2; 3 + the inset. Outputs d2-s8-memorisation-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s8_figtools import render_trim
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TERRA, txt, token, width, rbox, arr, hbars, render,
                              tint)

NAME = "d2-s8-memorisation"
LANES = [
    dict(title="a famous text, copied all over the web",
         prompt=["It", "was", "the", "best", "of", "times", ",", "it", "was", "the"],
         gen=[("worst", ["worst", "same", "best"], [.97, .01, .01]),
              ("of", ["of", ",", "and"], [.98, .01, .01]),
              ("times", ["times", "all", "days"], [.98, .01, .01]),
              (",", [",", ".", ";"], [.95, .02, .01])],
         note="Dickens, 1859 (public domain)"),
    dict(title="a rare text, seen once",
         prompt=["The", "council", "resolved", "that", "the"],
         gen=[("path", ["path", "footpath", "road"], [.31, .22, .14]),
              ("near", ["near", "by", "beside"], [.28, .25, .12]),
              ("the", ["the", "a", "its"], [.62, .11, .05]),
              ("mill", ["mill", "river", "bridge"], [.35, .20, .12])],
         note="the original: … the footpath by the mill be closed"),
]
CW, CH = 2800, 1450
YL = [300, 640]
FS = 26
STEPS = ["seen many times", "seen once", "copies and recall"]


def lane(c, d, y):
    txt(c, 60, y - 110, d["title"], fs=27, ha="left")
    x = 60
    for s in d["prompt"]:
        w = max(width(c, s, FS) + 30, 50)
        token(c, x + w / 2, y, w, s, kind="ctx", fs=FS, h=56)
        x += w + 10
    x += 30
    for s, labs, ps in d["gen"]:
        w = max(width(c, s, FS) + 30, 50)
        token(c, x + w / 2, y, w, s, kind="out", fs=FS, h=56)
        hbars(c, x - 40, y + 80, labs, ps, L=110, rh=40, bh=26, hot=0, fs=20, vfs=19, label_w=135)
        x += 330
    return x


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    # no title, notes or step strip: the slide carries them. Frame 3 is its own chart (one idea per figure).
    if f >= 3:
        curve(c)
        return c
    lane(c, LANES[0], YL[0])
    if f >= 2:
        lane(c, LANES[1], YL[1])
        txt(c, 60, YL[1] + 220, LANES[1]["note"].replace("…", "..."), fs=22, ha="left", color=MUTED)
    return c


def curve(c):
    """Schematic: more copies in the training data, more verbatim recall (direction from Carlini et al. 2023)."""
    x0, y0, w, h = 900, 190, 1200, 540
    c.ax.plot([x0, x0 + w], [y0 + h, y0 + h], color=INK, lw=3, zorder=6)
    c.ax.plot([x0, x0], [y0 + h, y0], color=INK, lw=3, zorder=6)
    u = np.linspace(0, 1, 100)
    v = 1 / (1 + np.exp(-(u - 0.55) * 9))
    c.ax.plot(x0 + u * w, y0 + h - v * (h - 40), color=TERRA, lw=6, zorder=6)
    txt(c, x0 + w / 2, y0 + h + 60, "copies in the training data", fs=30, color=MUTED)
    txt(c, x0 - 45, y0 + h / 2, "verbatim recall", fs=30, color=MUTED, rotation=90)


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3], [3000, 3500, 5000])
