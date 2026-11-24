"""S8 C "The context window": frames 1-6 of d2-s7-llm-context-window (the budget bar filled segment by segment),
drawn by that script's own part_a() so every pixel matches, but for S8's slide:
  * only the budget (the in-context-learning half below it is S8 Part D's own figure, d2-s8-in-context);
  * no in-figure title, no note ("the weights are fixed; this window is the only place your task can go") and no
    step strip: the slide carries them;
  * cropped to one common box, so the bar fills the slide instead of a mostly empty canvas.
d2-s7-llm-context-window.py itself is untouched (S9 uses its frames 7-8 and its -budget crop).
Outputs d2-s8-context-window-1..6.png, .gif, .png/.svg (= frame 6)."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s7_llm_common import Canvas
from d2_s8_figtools import render_trim

_spec = importlib.util.spec_from_file_location(
    "d2_s7_llm_context_window", os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2-s7-llm-context-window.py"))
CWIN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CWIN)

NAME = "d2-s8-context-window"
DROP = ("everything the model knows about your task is in the window",
        "the weights are fixed; this window is the only place your task can go")
_txt = CWIN.txt


def _txt_no_notes(c, x, y, s, *a, **k):
    if s in DROP:
        return None
    return _txt(c, x, y, s, *a, **k)


def draw(f):
    CWIN.txt = _txt_no_notes                          # the S7 script's own drawing, minus title and note
    try:
        c = Canvas(CWIN.CW, CWIN.CH)
        c.fig.canvas.draw()
        CWIN.part_a(c, f)
    finally:
        CWIN.txt = _txt
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3, 4, 5, 6], 2200, hold=5000)
