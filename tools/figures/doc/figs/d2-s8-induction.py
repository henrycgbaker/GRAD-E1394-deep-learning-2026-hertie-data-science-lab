"""S8 D.3 "Why does it work at all?": a glossary prompt with the running example, read by attention.

    court -> Gericht ; ban -> Verbot ; law -> Gesetz ; court ->        (then the item "ruling ->")
Frame 1: the prompt; the last position must write the next token.
Frame 2: copying (an induction head, Olsson et al. 2022): the current item "court" matches an earlier "court"
(dotted link); the last position attends to the token that followed that match, "Gericht", and copies it.
Frame 3: the item is "ruling", which is not in the prompt: attention spreads over the three translations and the
model writes "Urteil": it has inferred the task (translate into German), not copied a token.
All attention weights are hand-picked and labelled illustrative; in each frame the weights printed plus "rest"
sum to 1. S6 grammar: attention plum, line width ~ weight.
Outputs d2-s8-induction-1..3.png, .gif, .png/.svg (= frame 3)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import FancyArrowPatch
from d2_s7_llm_common import (Canvas, INK, MUTED, PLUM, OCHRE, txt, token, width, rbox, arr, render, tint, progress)

NAME = "d2-s8-induction"
ARROW = r"$\rightarrow$"
BASE = ["court", ARROW, "Gericht", ";", "ban", ARROW, "Verbot", ";", "law", ARROW, "Gesetz", ";"]
ITEMS = {2: "court", 3: "ruling"}
# attention from the last position (index 13): {token index: weight}; "rest" = the remaining tokens together
ATT = {2: {2: 0.78}, 3: {2: 0.24, 6: 0.24, 10: 0.26, 12: 0.14}}
OUT = {2: "Gericht", 3: "Urteil"}
CW, CH = 2800, 1050
Y = 640
FS = 28
STEPS = ["the prompt", "copy: an induction head", "a new item: infer the task"]


def slots(c, seq):
    xs, ws, x = [], [], 80
    for s in seq:
        w = max(width(c, s, FS) + 40, 70)
        xs.append(x + w / 2)
        ws.append(w)
        x += w + 14
    return xs, ws


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "a glossary in the prompt: what the last position does", fs=32, ha="left")
    item = ITEMS.get(f, "court")
    seq = BASE + [item, ARROW]
    xs, ws = slots(c, seq)
    for i, s in enumerate(seq):
        token(c, xs[i], Y, ws[i], s, kind="now" if i == 13 else "ctx", fs=FS, h=62)
    # the slot being written
    xo = xs[-1] + ws[-1] / 2 + 100
    if f == 1:
        rbox(c, xo - 70, Y - 31, 140, 62, ec="#bdbdbd", fc="white", lw=2.4, r=12, ls=(0, (4, 3)))
        txt(c, xo, Y, "?", fs=FS, color=MUTED)
        txt(c, xs[13], Y + 100, "the last position writes the next token", fs=24, color=MUTED)
    else:
        w = width(c, OUT[f], FS) + 40
        token(c, xo + w / 2 - 70, Y, w, OUT[f], kind="out", fs=FS, h=62)
        att = ATT[f]
        for j, a in att.items():
            c.ax.add_patch(FancyArrowPatch((xs[13], Y - 36), (xs[j], Y - 36), connectionstyle="arc3,rad=0.35",
                                           arrowstyle="-|>", mutation_scale=16 + 24 * a, lw=1.5 + 14 * a,
                                           color=tint(PLUM, 0.4 + 0.6 * min(1, a / 0.5)), zorder=2))
            txt(c, xs[j], Y + 62, f"{a:.2f}", fs=24, color=PLUM)
        rest = 1 - sum(att.values())
        txt(c, xs[13], Y + 62, f"rest {rest:.2f}", fs=22, color=MUTED)
        txt(c, 80, 170, "plum: attention from the last position (illustrative weights)", fs=22, ha="left",
            color=PLUM)
        if f == 2:
            c.ax.add_patch(FancyArrowPatch((xs[12], Y + 34), (xs[0], Y + 34), connectionstyle="arc3,rad=-0.14",
                                           arrowstyle="-", lw=2.6, color=INK, ls=(0, (4, 4)), zorder=2))
            txt(c, (xs[0] + xs[12]) / 2, Y + 250, "the item matches an earlier token; copy what followed it",
                fs=26, color=INK)
        else:
            txt(c, (xs[0] + xs[12]) / 2, Y + 250, "ruling is not in the prompt, so there is nothing to copy: "
                "it writes the German word", fs=26, color=INK)
    progress(c, f - 1, STEPS, CW, CH, w=640, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], [3000, 3500, 5000])
