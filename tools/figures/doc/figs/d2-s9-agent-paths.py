"""S9 LLMs in use: where agents break. The same agent, the same question, run twice: two paths, two answers.

An agent asked to code the stance of one parliamentary speech, with web context (the Try it on the slide's
handout: 5,000 speeches, web search, tools). Run 1: search -> open page A -> read -> answer "supportive".
Run 2, a week later: the search returns a different page first, so the path diverges at step 2: open page B ->
search again -> open page C -> read -> answer "opposed". Nothing in the code changed. Steps drawn as the tool-loop
boxes of d2-s9-agent-compounding (TEAL edge, typewriter labels); answers OCHRE (text the model produced).
The paths are an illustration, not a logged run.

Frames: 1 run 1  2 run 2 beside it, the divergence marked; no step can be scored against a hand label.
Outputs: d2-s9-agent-paths-1.png, -2.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, MUTED, TEAL, TERRA, OCHRE, TT, BF, txt, rbox, arr, progress, render,
                              tint)

NAME = "d2-s9-agent-paths"
RUN1 = ["search", "open A", "read", "supportive"]
RUN2 = ["search", "open B", "search", "open C", "read", "opposed"]

CW, CH = 2500, 1150
X0, DX, BW, BH = 440, 345, 300, 84
Y1, Y2 = 400, 680


def step(c, x, y, s, answer=False, hot=False):
    if answer:
        rbox(c, x - BW / 2, y - BH / 2, BW, BH, ec=OCHRE, fc=tint(OCHRE, 0.18), lw=3.2, r=12, z=4)
    else:
        rbox(c, x - BW / 2, y - BH / 2, BW, BH, ec=TERRA if hot else TEAL, fc=tint(TEAL, 0.08), lw=3.6 if hot else 3,
             r=12, z=4)
    txt(c, x, y, s, fs=25, fam=TT)


def path(c, y, steps, label, sub, diverge=None):
    txt(c, 40, y - 18, label, fs=26, ha="left", fam=BF)
    txt(c, 40, y + 22, sub, fs=21, ha="left", color=MUTED)
    for k, s in enumerate(steps):
        x = X0 + k * DX
        step(c, x, y, s, answer=k == len(steps) - 1, hot=k == diverge)
        if k:
            arr(c, (x - DX + BW / 2 + 8, y), (x - BW / 2 - 8, y), color="#8a8a8a", lw=3, head=20)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 62, "the same agent, the same question, run twice", fs=32, ha="left")
    rbox(c, 40, 120, 1500, 78, ec="#9a9a9a", fc="white", lw=2.4, r=12)
    txt(c, 64, 159, "code the stance of speech 4,812; search the web for context", fs=24, ha="left")
    for k in range(6):
        txt(c, X0 + k * DX, 280, f"step {k + 1}", fs=21, color=MUTED)

    path(c, Y1, RUN1, "run 1", "Monday", None)
    if f >= 2:
        path(c, Y2, RUN2, "run 2", "a week later", diverge=1)
        x = X0 + DX                                            # where the paths part
        c.ax.plot([x, x], [Y1 + BH / 2 + 10, Y2 - BH / 2 - 10], color=TERRA, lw=2.6, ls=(0, (5, 4)), zorder=2)
        txt(c, x + 22, (Y1 + Y2) / 2, "the search returned a different page first", fs=22, ha="left", color=TERRA)
        txt(c, 40, 870, "two paths, two answers, no line of code changed", fs=26, ha="left")
        txt(c, 40, 922, "not reproducible; and no step has a hand label to score it against", fs=23, ha="left",
            color=MUTED)
    progress(c, f - 1, ["run 1", "run 2"], CW, CH, w=520, fs=21, y=CH - 95)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2], 3000, hold=5000)
