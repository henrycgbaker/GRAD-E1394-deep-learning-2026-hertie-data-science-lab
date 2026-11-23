"""S9 LLMs in use: a prompt is a specification. The manifesto zero-shot prompt with its four parts bracketed.

The same task as d2-s7-llm-context-window frame 7 (system + user turns, typewriter text), written out the way a
coding scheme for human annotators is written: the task, the allowed labels (the Manifesto Project's seven
policy domains, as exact strings), a rule for unclear cases, and the item marked in its context (the sentence
before and after, the item between << >>). No numbers in this figure.

Colours: one per part (task PLUM, label set SAGE, rule TERRA, item BLUE); the part under discussion gets a
tinted band behind its lines, parts already discussed keep a grey bracket.

Frames: 1 the prompt  2 the task  3 the label set  4 the rule for unclear cases  5 the item, in context
6 all four parts.
Outputs: d2-s9-prompt-anatomy-1.png ... -6.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, PLUM, SAGE, TERRA, BLUE, TT, txt, rbox, progress, render, tint)

NAME = "d2-s9-prompt-anatomy"
# (turn, text, part index or None)
LINES = [
    ("system:", "You code sentences from party manifestos.", 0),
    ("", "Give each sentence one policy domain.", 0),
    ("", "Answer with exactly one of these labels:", 1),
    ("", "external relations | freedom and democracy |", 1),
    ("", "political system | economy |", 1),
    ("", "welfare and quality of life |", 1),
    ("", "fabric of society | social groups", 1),
    ("", "If a sentence fits two domains, choose the", 2),
    ("", "one its main claim is about.", 2),
    ("user:", "Our older citizens built this country.", 3),
    ("", "<<Every pensioner will get free bus travel.>>", 3),
    ("", "We will fund it from the road budget.", 3),
    ("", "Code only the sentence between << >>.", 3),
]
PARTS = [("the task", "what to do, to what", PLUM),
         ("the label set", "fixed in advance, exact strings", SAGE),
         ("a rule for unclear cases", "as a codebook's coder rule", TERRA),
         ("the item, in context", "marked, with its neighbours", BLUE)]

CW, CH = 2600, 1230
X0, Y0, LH = 60, 200, 54            # prompt box left, first line, line height
XT = X0 + 250                       # text column (after the turn names)
BX1 = 1650                          # prompt box right edge
FS = 26
TURN_GAP = 26                       # extra space before the user turn
STEPS = ["the prompt", "task", "label set", "unclear cases", "item in context", "all four"]


def line_y(i):
    return Y0 + 50 + i * LH + (TURN_GAP if i >= 9 else 0)


def part_span(k):
    idx = [i for i, (_, _, p) in enumerate(LINES) if p == k]
    return line_y(idx[0]) - LH / 2 + 6, line_y(idx[-1]) + LH / 2 - 6


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "a prompt is a specification: write it like a coding scheme", fs=34, ha="left")
    cur = f - 2 if 2 <= f <= 5 else None
    shown = range(4) if f == 6 else range(cur + 1) if cur is not None else []
    ybot = line_y(len(LINES) - 1) + LH / 2 + 20
    rbox(c, X0, Y0, BX1 - X0, ybot - Y0, ec="#9a9a9a", fc="white", lw=2.6, r=14, z=1)
    c.ax.plot([X0 + 14, BX1 - 14], [line_y(8) + LH / 2 + TURN_GAP / 2] * 2, color="#e0e0e0", lw=2, zorder=2)
    for k in shown:                                               # tinted bands behind the lines of a part
        if f == 6 or k == cur:
            a, b = part_span(k)
            c.ax.add_patch(Rectangle((XT - 16, a), BX1 - XT, b - a, fc=tint(PARTS[k][2], 0.16), ec="none", zorder=2))
            if k == 3:                                            # the marked item itself, stronger
                y = line_y(10)
                c.ax.add_patch(Rectangle((XT - 10, y - LH / 2 + 6), BX1 - XT - 40, LH - 12, fc=tint(BLUE, 0.32),
                                         ec="none", zorder=2))
    for i, (turn, s, p) in enumerate(LINES):
        y = line_y(i)
        if turn:
            txt(c, X0 + 26, y, turn, fs=FS, ha="left", fam=TT, color=MUTED)
        txt(c, XT, y, s, fs=FS, ha="left", fam=TT, color=INK)
    for k in shown:                                               # brackets and their labels
        a, b = part_span(k)
        on = f == 6 or k == cur
        col = PARTS[k][2] if on else "#bdbdbd"
        xb = BX1 + 40
        a, b = a + 6, b - 6
        c.ax.plot([xb, xb + 26, xb + 26, xb], [a, a, b, b], color=col, lw=4.2 if on else 2.6, zorder=4,
                  solid_joinstyle="miter")
        ym = (a + b) / 2
        c.ax.plot([xb + 26, xb + 56], [ym, ym], color=col, lw=4.2 if on else 2.6, zorder=4)
        txt(c, xb + 80, ym - 20, PARTS[k][0], fs=30, ha="left", color=INK if on else "#9a9a9a")
        txt(c, xb + 80, ym + 24, PARTS[k][1], fs=23, ha="left", color=MUTED if on else "#bdbdbd")
    progress(c, f - 1, STEPS, CW, CH, w=400, fs=20, y=CH - 110)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4, 5, 6], 2400, hold=5000)
