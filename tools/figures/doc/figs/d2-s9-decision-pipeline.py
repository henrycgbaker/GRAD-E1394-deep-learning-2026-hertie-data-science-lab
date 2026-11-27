"""S9 LLMs in use: where each of the five options acts on the Day 2 pipeline (d2-s6-pipeline).

The S6 pipeline figure (text -> token ids -> vectors -> transformer blocks -> head -> next token) is imported
unchanged from d2-s6-pipeline.py and drawn with one stage in colour; a strip added underneath carries one badge
per option, joined by a leader to the part of the pipeline it changes:
  prompt                  the text going in
  retrieve                the text going in, with retrieved passages (OCHRE) added to it
  fine-tune an LLM        the body's weights (a few with LoRA, or all): body outlined in BLUE (trained)
  fine-tune a small enc.  body and head of a smaller model, all trained (BLUE outline round both)
  embed + classical       stop at the body's output; a new head (logistic regression), trained, outside the network
Every badge sits in the same place in every frame, so the last frame (all five) adds without moving anything.
No numbers in this figure beyond the S6 figure's own (GPT-2 small).

Frames: 1 prompt  2 retrieve  3 fine-tune an LLM  4 fine-tune a small encoder  5 embed + classical  6 all five.
Outputs: d2-s9-decision-pipeline-1.png ... -6.png, .gif, static .png/.svg (= last frame)."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s9_frames import render_cropped
from matplotlib.colors import to_rgba
from d2_s7_llm_common import INK, MUTED, OCHRE, BLUE, BAR, txt, rbox, arr, progress, render, tint

_spec = importlib.util.spec_from_file_location("d2_s6_pipeline", os.path.join(os.path.dirname(os.path.abspath(
    __file__)), "d2-s6-pipeline.py"))
pipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pipe)

NAME = "d2-s9-decision-pipeline"
W0, H0, EXTRA = 3060, 780, 420               # the S6 canvas, and the strip added below it
YB = 905                                     # badge centre
# name, sub, badge centre x, anchor (x, y) on the pipeline, edge colour, S6 stage to keep in colour
OPTS = [("prompt", "the text going in", 300, (110, 512), INK, "tokenise"),
        ("retrieve", "passages added to the text", 900, (290, 512), OCHRE, "tokenise"),
        ("fine-tune an LLM", "the body's weights", 1500, (1640, 548), BLUE, "body"),
        ("fine-tune a small encoder", "body and a new head", 2110, (2265, 557), BLUE, None),
        ("embed + classical", "a new head outside", 2730, (2600, 762), BLUE, "body")]
BW, BH = 590, 120
STEPS = ["prompt", "retrieve", "fine-tune an LLM", "small encoder", "embed + classical", "all five"]


def extend(c):
    c.H = H0 + EXTRA
    c.fig.set_size_inches(W0 / 150, c.H / 150)
    c.ax.set_ylim(c.H, 0)
    c.fig.canvas.draw()


def badge(c, k):
    name, sub, x, (ax_, ay), col, _ = OPTS[k]
    rbox(c, x - BW / 2, YB - BH / 2, BW, BH, ec=col, fc=tint(col, 0.10) if col != INK else "white", lw=3.8, r=16,
         z=8)
    txt(c, x, YB - 22, name, fs=25, color=INK, z=9)
    txt(c, x, YB + 26, sub, fs=22, color=MUTED, z=9)
    c.ax.plot([x, x, ax_], [YB - BH / 2, YB - BH / 2 - 40, ay], color=col, lw=2.8, zorder=7,
              solid_joinstyle="round")
    c.ax.plot([ax_], [ay], marker="o", ms=9, color=col, zorder=9)


def overlay(c, k):
    """What the option adds to the picture."""
    if k == 1:                                       # retrieved passages, pasted in beside the text
        for j in range(2):
            x = 40 + j * 160
            rbox(c, x, 170, 140, 56, ec=OCHRE, fc=tint(OCHRE, 0.25), lw=2.6, r=8, z=8)
            c.ax.plot([x + 18, x + 122], [198, 198], color=OCHRE, lw=5, solid_capstyle="round", zorder=9)
        arr(c, (190, 232), (190, 282), color=OCHRE, lw=3, head=18, z=9)
    if k == 2:                                       # body weights trained
        rbox(c, 1440, 205, 620, 352, ec=BLUE, fc="none", lw=4, r=24, z=8, ls=(0, (7, 4)))
    if k == 3:                                       # a smaller model: body and head, all trained
        rbox(c, 1440, 205, 955, 352, ec=BLUE, fc="none", lw=4, r=24, z=8, ls=(0, (7, 4)))
        txt(c, 2265, 505, "new head", fs=22, color=BLUE, z=9)
    if k == 4:                                       # stop at the body, a trained head outside the network
        rbox(c, 2440, 680, 320, 80, ec=BLUE, fc=tint(BLUE, 0.25), lw=3.4, r=12, z=8)
        txt(c, 2600, 720, "logistic regr.", fs=22, color=INK, z=9)
        c.ax.plot([2040, 2100, 2100], [470, 470, 720], color=BLUE, lw=3.2, zorder=8)
        arr(c, (2100, 720), (2434, 720), color=BLUE, lw=3.2, head=20, z=8)
        txt(c, 2110, 640, "vectors", fs=21, color=BLUE, ha="left", z=9)


def grey_data(c):
    """Data is greyscale (Henry, 2026-11-25): local override of the S6 figure's coloured data (d2-s6-pipeline.py
    itself is unchanged). The vectors X: 0 = mid grey, negatives lighter, positives darker (the glyph's shades
    0.15..0.85 read as -1..1); the next-token probabilities: plain grey bars. Weights (blocks, head, P) keep
    their colours."""
    xcols = {}
    for i in range(pipe.XV.shape[0]):
        for j in range(pipe.XV.shape[1]):
            v = max(-1.0, min(1.0, (pipe.XV[i, j] - 0.5) * 2))
            g = 0.55 - 0.40 * v
            xcols[to_rgba(tint(pipe.C_E, 0.15 + 0.6 * pipe.XV[i, j]))] = (g, g, g, 1.0)
    bar = to_rgba(tint(pipe.C_HEAD, 0.75))
    for p in c.ax.patches:
        if not isinstance(p, Rectangle):
            continue
        fc = tuple(p.get_facecolor())
        if fc in xcols:
            p.set_facecolor(xcols[fc])
        elif fc == bar:
            p.set_facecolor(BAR)
        elif tuple(p.get_edgecolor()) == to_rgba(pipe.C_E) and fc[3] == 0:
            p.set_edgecolor(INK)                     # the X frame: ink, not the embedding colour


def draw(f):
    stage = OPTS[f - 1][5] if f <= 5 else None
    c = pipe.draw(stage)
    grey_data(c)
    for t in c.ax.texts:                         # S9 term: inside a block the MLP is the feed-forward network
        if "MLP" in t.get_text():                # (local relabel; the S6 figure itself is unchanged)
            t.set_text(t.get_text().replace("MLP", "FFN"))
    extend(c)
    c.ax.add_patch(Rectangle((0, H0 - 10), W0, EXTRA + 10, fc="white", ec="none", zorder=-1))
    if f <= 5:
        overlay(c, f - 1)
        badge(c, f - 1)
    else:
        for k in (1, 4):
            overlay(c, k)
        for k in range(5):
            badge(c, k)
    # the step strip is slide text (Henry, 2026-11-23)
    return c


if __name__ == "__main__":
    render_cropped(NAME, draw, [1, 2, 3, 4, 5, 6], 2600, hold=5000)
