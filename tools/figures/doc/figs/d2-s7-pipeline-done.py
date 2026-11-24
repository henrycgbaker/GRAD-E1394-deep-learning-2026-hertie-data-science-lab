"""d2-s7-pipeline-done: the Day 2 pipeline (d2-s6-pipeline.py's draw(), imported, not edited) as S8's map.

S7 built attention; S8 builds everything around it. The attention box is greyed and carries an "S7" tick;
the rest is in colour as today's work. Then one picture per part of the session, for the part dividers:

Outputs (all on the pipeline's own 3060 x 780 canvas, so they click through without moving)
  d2-s7-pipeline-done.png            opening slide "One architecture, two sessions": attention greyed + ticked S7
  d2-s7-pipeline-done-block.png      A  The Block: the blocks in colour (multi-head, residual, norm, MLP, stack)
  d2-s7-pipeline-done-model.png      B  The Whole Model: tokeniser (+ a [PAD] chip), embedding, position, head
  d2-s7-pipeline-done-mask.png       C  Who May See What: attention in colour, with the two mask patterns
  d2-s7-pipeline-done-training.png   D  Training: everything learned in colour, the loss flowing back through it
  d2-s7-pipeline-done-pretrained.png E  Using a Pretrained Encoder: a downloaded (locked) body, a new head
  d2-s7-pipeline-done-beyond.png     F  Beyond Sequences: other inputs cut into tokens; attention's n^2
  d2-s7-pipeline-done-recap.png      closing slide "How one attention layer becomes a model": all in colour,
                                     each part tagged with the letter of the session part that built it
  d2-s7-pipeline-done.gif            the part pictures A..F in order
The several-stages-at-once colouring uses a str subclass whose == matches any of a set of stage names, so the
imported draw() lights exactly those stages."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from d2_s6_common import (OUT, INK, MUTED, DARK, LIGHT, LIGHT_FILL, C_E, C_P, C_ATT, C_MLP, C_HEAD, tint, W, T,
                          rbox, arr, line, plus, snap, write_gif)

spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "d2-s6-pipeline.py"))
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)

YC = pipe.YC                                   # 400: the main line
XB0, XB1 = 1470, 2010                          # the block stack (as in d2-s6-pipeline.py)
XATT, XMLP = XB0 + 150, XB0 + 400              # attention / MLP box centres, y = YC - 40
YR = YC + 80                                   # residual line inside the front block
XH = XB1 + 255                                 # head centre
TICK = "#7a7a7a"


class Stages(str):
    """A stage name that equals any of several names, so pipe.draw() lights them all."""
    def __new__(cls, *names):
        s = str.__new__(cls, "+".join(names))
        s.names = set(names)
        return s

    def __eq__(self, other):
        return other in self.names

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = str.__hash__


def grey_attention(c):
    """Redraw the attention box and its branch in grey on top of the coloured one."""
    rbox(c, XATT, YC - 40, 230, 110, W("attention"), ec=LIGHT, fc=LIGHT_FILL, lw=3.6, fs=24, r=14, color="#a8a8a8",
         z=8)
    tx, ax_ = XATT - 115 + 30, XATT + 115 - 30
    line(c, (tx, YR - 2), (tx, YC + 17), color=LIGHT, lw=3.4, z=7)
    line(c, (ax_, YC + 17), (ax_, YR - 14), color=LIGHT, lw=3.4, z=7)
    c.ax.add_patch(Rectangle((ax_ - 13, YR - 30), 26, 16, fc="white", ec="none", zorder=7))
    arr(c, (ax_, YC + 15), (ax_, YR - 15), color=LIGHT, lw=3, head=18, z=7)
    plus(c, ax_, YR, r=14, color=LIGHT, lw=2.6, z=9)


def check(c, x, y, s, color="white", lw=4.0, z=12):
    c.ax.plot([x - .55 * s, x - .15 * s, x + .6 * s], [y, y + .4 * s, y - .45 * s], color=color, lw=lw,
              solid_capstyle="round", solid_joinstyle="round", zorder=z)


def done_sticker(c, x, y, label="S7", color=TICK):
    """A small pill: a tick and the session that built this part."""
    w, h = 118, 50
    c.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=25",
                                  fc=color, ec="white", lw=3, zorder=11))
    check(c, x - 30, y, 16, lw=4.2)
    c.text(x + 18, y + 1, W(label, bf=True), fs=22, color="white", z=13)


def letter(c, x, y, ch, color=INK, r=27):
    c.ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=3, zorder=11))
    c.text(x, y + 1, W(ch, bf=True), fs=23, color="white", z=13)


def lock(c, x, y, s=1.0, color=DARK, z=12):
    c.ax.add_patch(FancyBboxPatch((x - 17 * s, y - 4 * s), 34 * s, 28 * s, boxstyle=f"round,pad=0,rounding_size={4 * s}",
                                  fc=color, ec="none", zorder=z))
    t = np.linspace(0, np.pi, 40)
    c.ax.plot(x + 11 * s * np.cos(t), y - 4 * s - 14 * s * np.sin(t), color=color, lw=4.5 * s, zorder=z,
              solid_capstyle="butt")


def erase(c, x0, y0, x1, y1, z=9):
    c.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="none", zorder=z))


def mini_mask(c, x0, y0, s, causal, color=C_ATT, z=10):
    n = 4
    for i in range(n):
        for j in range(n):
            blocked = causal and j > i
            c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc="#eeeeee" if blocked else tint(color, .55),
                                     ec="white", lw=2, zorder=z))


def pad_chip(c):
    """A fifth id under the four, dashed: padding."""
    xi, y = 660, YC - 1.5 * 70 + 70 * 4
    rbox(c, xi, y, 150, 56, ec="#9a9a9a", fc="white", lw=2.6, r=10, z=3, ls=(0, (4, 3)))
    c.text(xi, y, W("{[}PAD{]}"), fs=22, color=MUTED, z=8)


def base_done():
    """All in colour, attention greyed and ticked S7."""
    c = pipe.draw(None)
    grey_attention(c)
    done_sticker(c, XATT, YC - 95)
    return c


def part_block():
    c = pipe.draw(Stages("body"))
    done_sticker(c, XATT, YC - 95)
    return c


def part_model():
    c = pipe.draw(Stages("tokenise", "embed", "position", "head"))
    pad_chip(c)
    return c


def part_mask():
    c = pipe.draw(Stages("attention"))
    s = 22
    # the two patterns under the stack: every token sees every token / only the past
    y0 = YC + 165
    for k, (causal, lab) in enumerate(((False, "encoder"), (True, "decoder"))):
        x0 = XB0 + 340 + k * 190
        mini_mask(c, x0, y0, s, causal)
        c.text(x0 + 2 * s, y0 + 4 * s + 30, W(lab), fs=20, color=C_ATT)
    return c


def part_training():
    c = pipe.draw(Stages("embed", "position", "body", "head"))
    y = 725
    arr(c, (2930, y), (800, y), color=DARK, lw=3.6, head=28, ls=(0, (6, 4)))
    line(c, (2930, 600), (2930, y), color=DARK, lw=3.6, ls=(0, (6, 4)))
    c.text(2930, 570, W("loss"), fs=24, color=INK)
    c.text(1865, y - 34, W("backward: every learned weight is updated"), fs=22, color=DARK)
    return c


def part_pretrained():
    c = pipe.draw(Stages("embed", "position", "body", "head"))
    # the body was downloaded: a lock on the stack; the head is new
    lock(c, XB1 + 8, YC - 158, s=1.3)
    c.text(XB1 + 40, YC - 165, W("pretrained"), fs=22, color=DARK, ha="left")
    rbox(c, XH, YC - 108, 104, 44, W("new"), ec=C_HEAD, fc="white", lw=3, fs=22, r=12, color=C_HEAD, z=11)
    # an encoder's new head gives a label, not a next token (the classes of slide "A new head on a pretrained body")
    erase(c, 2478, 60, 3060, 560)
    c.text(2720, 120, W("label"), fs=26, color=MUTED, z=10)
    for k, (w, p) in enumerate((("law", .83), ("economy", .14), ("health", .03))):
        y = YC - 62 + 62 * k
        rbox(c, 2605, y, 190, 48, W(w), ec="#9a9a9a", fc="#f1f1f1", lw=2.2, r=8, fs=23, z=10)
        c.ax.add_patch(Rectangle((2715, y - 17), 250 * p / .83, 34, fc=tint(C_HEAD, .75), ec="none", zorder=10))
        c.text(2715 + 250 * p / .83 + 12, y, rf"${p:.2f}$", fs=20, color=MUTED, ha="left", z=10)
    # ... or take its vectors
    arr(c, (1985, YC + 160), (1985, YC + 238), color=DARK, lw=3.4, head=22)
    for j in range(6):
        c.ax.add_patch(Rectangle((1910 + j * 25, YC + 245), 25, 34, fc="#d9d9d9", ec="white", lw=2, zorder=4))
    c.text(2080, YC + 262, W("or take its vectors"), fs=22, color=DARK, ha="left")
    return c


def part_beyond():
    c = pipe.draw(Stages("tokenise", "attention"))
    # other inputs, fanned behind the text card: an image cut into patches, a spectrogram, a table row
    xt, w, h = 190, 320, 220
    top = YC - h / 2
    rng = np.random.default_rng(3)
    for k in (3, 2, 1):
        rbox(c, xt, top - 38 * k + h / 2, w, h, ec="#6a6a6a", fc="white", lw=3.0, r=16, z=1)
    x0 = xt - 130
    for j in range(8):                                     # k = 3: table row, one cell per column
        if j % 2 == 0:
            c.ax.add_patch(Rectangle((x0 + j * 32.5, top - 114 + 7), 62, 24, fc="#eeeeee", ec="#9a9a9a", lw=1.5,
                                     zorder=2))
    img = rng.uniform(.25, .9, 8)                          # k = 2: image patches
    for j in range(8):
        c.ax.add_patch(Rectangle((x0 + j * 32.5, top - 76 + 7), 32.5, 24, fc=str(round(1 - .55 * img[j], 2)),
                                 ec="white", lw=1.5, zorder=2))
    spec_ = rng.uniform(.15, .8, 8)                        # k = 1: spectrogram frames
    for j in range(8):
        for i in range(2):
            v = spec_[j] * (1.1 - .4 * i)
            c.ax.add_patch(Rectangle((x0 + j * 32.5, top - 38 + 7 + 12 * i), 32.5, 12,
                                     fc=str(round(1 - .6 * min(v, 1), 2)), ec="white", lw=1, zorder=2))
    erase(c, 20, 40, 370, 160, z=9)                       # the stage label becomes a list
    c.text(xt, 68, W("text, tables,"), fs=24, color=MUTED, z=10)
    c.text(xt, 110, W("images, audio"), fs=24, color=MUTED, z=10)
    # attention's cost
    rbox(c, XATT, YC - 128, 92, 46, r"$n^2$", ec=C_ATT, fc="white", lw=3, fs=26, r=12, color=C_ATT, z=11)
    return c


def part_recap():
    """All in colour: attention ticked S7, everything built around it ticked S8."""
    c = pipe.draw(None)
    done_sticker(c, XATT, YC - 95)
    S8 = "#4a4a4a"
    done_sticker(c, 660, YC - 160, "S8", S8)               # tokeniser and ids
    done_sticker(c, 1110, YC - 125, "S8", S8)              # embedding
    done_sticker(c, 1195, YC + 200, "S8", S8)              # position
    done_sticker(c, XMLP, YC - 95, "S8", S8)               # the block: MLP, residual, norm, stack
    done_sticker(c, XH, YC - 100, "S8", S8)                # head
    return c


PARTS = [("block", part_block), ("model", part_model), ("mask", part_mask), ("training", part_training),
         ("pretrained", part_pretrained), ("beyond", part_beyond)]

if __name__ == "__main__":
    name = "d2-s7-pipeline-done"
    base_done().save(name, OUT)
    frames = [snap(base_done(), None, dpi_gif=45)]
    for stem, f in PARTS:
        f().save(f"{name}-{stem}", OUT)
        frames.append(snap(f(), None, dpi_gif=45))
    write_gif(frames, [3000] + [2200] * (len(PARTS) - 1) + [3500], f"{name}.gif")
    part_recap().save(f"{name}-recap", OUT)
    print(name, 1 + len(PARTS), "pictures + recap")
