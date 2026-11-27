"""S9 LLMs in use: the S8 context-window figure, recut for S9's slides (the S8 script itself is unchanged).

d2-s7-llm-context-window.py draws, on one canvas, the 4,096-token budget (top) and zero-shot against few-shot
prompting (bottom). S9 uses the two halves on different slides, so this script imports that figure, hides its
titles, notes and step strip (Henry, 2026-11-23: a figure holds only the diagram and its labels) and cuts it
into two figures, one idea each:
  d2-s9-incontext-1.png, -2.png   zero-shot; then few-shot beside it (frames 7 and 8 of the S8 figure)
  d2-s9-context-budget-1.png      the budget strip (frame 6 of the S8 figure)
Outputs also: the .gif and static .png/.svg of each."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s9_frames import render_cropped

_spec = importlib.util.spec_from_file_location("d2_s7_llm_context_window", os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "d2-s7-llm-context-window.py"))
cw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cw)

HIDE = ("everything the model knows about your task is in the window",
        "in-context learning: change the window, not the weights",
        "the answer moved from economy to welfare; no weight changed",
        "the weights are fixed; this window is the only place your task can go")


def cut(f, y0, y1):
    c = cw.draw(f)
    for t in c.ax.texts:
        if t.get_text() in HIDE:
            t.set_visible(False)
    c.ax.set_ylim(y1, y0)
    c.fig.set_size_inches(cw.CW / 150, (y1 - y0) / 150)
    return c


if __name__ == "__main__":
    render_cropped("d2-s9-incontext", lambda f: cut(f, cw.YB + 20, cw.CH - 230), [7, 8], 3000, hold=5000)
    render_cropped("d2-s9-context-budget", lambda f: cut(f, 0, 585), [6], 3000, hold=3000)
